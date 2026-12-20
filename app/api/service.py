"""Model loading, feature construction and scoring for the API."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.fraud.features.online import RecipientHistory, transaction_features
from src.fraud.features.transactions import CONTEXT_FEATURES

NUMERIC_CONTEXT = ("orig_account_age", "dest_account_age", "failed_attempts", "distance_to_billing")
FEATURE_LABELS = {
    "amount_log": "Amount",
    "type": "Transaction type",
    "hour_sin": "Hour of day",
    "hour_cos": "Hour of day",
    "dest_prior_count": "Recipient's earlier receipts",
    "dest_recv_24h": "Recipient's receipts in last 24h",
    "user_agent": "Device / user agent",
    "orig_account_age": "Sender account age (days)",
    "dest_account_age": "Recipient account age (days)",
    "address_mismatch": "Shipping/billing address mismatch",
    "failed_attempts": "Failed payment attempts",
    "distance_to_billing": "IP-to-billing distance (km)",
}


def _display_value(name, row):
    if name == "amount_log":
        return round(float(np.expm1(row["amount_log"])), 2)
    if name in ("hour_sin", "hour_cos"):
        return int(round(np.arctan2(row["hour_sin"], row["hour_cos"]) / (2 * np.pi) * 24)) % 24
    value = row[name]
    if isinstance(value, (np.integer, np.floating)):
        return None if pd.isna(value) else value.item()
    return None if pd.isna(value) else value


@dataclass
class ServiceStats:
    started_at: float = field(default_factory=time.time)
    requests: int = 0
    transactions: int = 0
    scored: int = 0
    alerts: int = 0
    priority_alerts: int = 0
    latencies_ms: deque = field(default_factory=lambda: deque(maxlen=1000))

    def summary(self) -> dict:
        latencies = np.array(self.latencies_ms) if self.latencies_ms else np.array([np.nan])
        return {
            "uptime_seconds": round(time.time() - self.started_at, 1),
            "requests": self.requests,
            "transactions": self.transactions,
            "scored": self.scored,
            "alerts": self.alerts,
            "priority_alerts": self.priority_alerts,
            "alert_rate": self.alerts / self.scored if self.scored else None,
            "latency_ms_p50": None if np.isnan(latencies).all() else float(np.nanpercentile(latencies, 50)),
            "latency_ms_p95": None if np.isnan(latencies).all() else float(np.nanpercentile(latencies, 95)),
        }


class FraudScorer:
    """Holds the fitted pipeline, its thresholds and the recipient history."""

    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.config = json.loads((self.models_dir / "serving.json").read_text(encoding="utf-8"))
        self.metadata = json.loads((self.models_dir / self.config["model_metadata"]).read_text(encoding="utf-8"))
        self.pipeline = joblib.load(self.models_dir / self.config["model_file"])
        self.columns = list(self.config["input_columns"])
        if self.columns != list(self.metadata["input_columns"]):
            raise RuntimeError("serving.json and model.json disagree on input columns")
        self.scope = set(self.config["scope"])
        self.review_threshold = float(self.config["thresholds"]["review"])
        self.priority_threshold = float(self.config["thresholds"]["priority_review"])
        self.history = RecipientHistory.load(self.models_dir / self.config["history_file"])
        self.lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self.stats = ServiceStats()

    def stats_summary(self) -> dict:
        with self._stats_lock:
            return self.stats.summary()

    # ---------------------------------------------------------------- helpers
    @property
    def model_version(self) -> str:
        return self.config["model_version"]

    def decision(self, score: float | None) -> str:
        if score is None:
            return "not_scored"
        if score >= self.priority_threshold:
            return "priority_review"
        if score >= self.review_threshold:
            return "review"
        return "approve"

    def model_frame(self, features: pd.DataFrame) -> pd.DataFrame:
        """Cast engineered columns to the dtypes the pipeline saw during training."""
        frame = features.loc[:, self.columns].copy()
        frame["type"] = frame["type"].astype(object)
        frame["user_agent"] = frame["user_agent"].astype(object)
        # address_mismatch is categorical: keep integers so it is encoded as "0"/"1", not "1.0".
        frame["address_mismatch"] = pd.array(frame["address_mismatch"], dtype="Int64")
        for name in NUMERIC_CONTEXT + ("amount_log", "hour_sin", "hour_cos", "dest_prior_count", "dest_recv_24h"):
            frame[name] = pd.to_numeric(frame[name])
        return frame

    def predict_scores(self, frame: pd.DataFrame) -> np.ndarray:
        if frame.empty:
            return np.empty(0)
        return self.pipeline.predict_proba(frame)[:, 1]

    def explain(self, frame: pd.DataFrame, top: int = 3) -> list[list[dict]]:
        """Top features pushing each score up (CatBoost SHAP values, log-odds)."""
        if frame.empty:
            return []
        from catboost import Pool

        prepared = self.pipeline.named_steps["prepare"].transform(frame)
        classifier = self.pipeline.named_steps["classifier"]
        pool = Pool(prepared, cat_features=classifier.get_cat_feature_indices())
        shap = classifier.get_feature_importance(pool, type="ShapValues")[:, :-1]
        reasons = []
        for row_index in range(len(frame)):
            row = frame.iloc[row_index]
            contributions = {}
            for column, value in zip(self.columns, shap[row_index]):
                label = FEATURE_LABELS.get(column, column)
                key = "hour" if column in ("hour_sin", "hour_cos") else column
                entry = contributions.setdefault(key, {"feature": key, "label": label,
                                                       "value": _display_value(column, row),
                                                       "contribution": 0.0})
                entry["contribution"] += float(value)
            ranked = sorted(contributions.values(), key=lambda item: item["contribution"], reverse=True)
            reasons.append([
                {**item, "contribution": round(item["contribution"], 4)}
                for item in ranked[:top] if item["contribution"] > 0
            ])
        return reasons

    # ---------------------------------------------------------------- scoring
    def score_transactions(self, rows: list[dict], *, update_history: bool, explain: bool,
                           return_features: bool) -> tuple[list[dict], dict]:
        started = time.perf_counter()
        transactions = pd.DataFrame(rows)
        for name in CONTEXT_FEATURES:
            if name not in transactions:
                transactions[name] = None
        with self.lock:
            features = transaction_features(
                transactions, self.history, update=update_history, context_columns=CONTEXT_FEATURES
            )
            history_step = self.history.last_step
        in_scope = transactions["type"].isin(self.scope).to_numpy()
        frame = self.model_frame(features.loc[in_scope])
        scores = np.full(len(transactions), np.nan)
        scores[in_scope] = self.predict_scores(frame)

        decisions = [self.decision(None if np.isnan(score) else float(score)) for score in scores]
        reasons = {}
        if explain:
            flagged = [i for i in np.flatnonzero(in_scope) if decisions[i] != "approve"]
            if flagged:
                explanations = self.explain(self.model_frame(features.iloc[flagged]))
                reasons = dict(zip(flagged, explanations))

        feature_records = None
        if return_features:
            model_inputs = features[self.columns].astype(object)
            feature_records = model_inputs.where(model_inputs.notna(), None).to_dict("records")
        predictions = []
        for i, row in enumerate(rows):
            score = None if np.isnan(scores[i]) else float(scores[i])
            prediction = {
                "transaction_id": row.get("transaction_id"),
                "step": int(row["step"]),
                "type": row["type"],
                "in_scope": bool(in_scope[i]),
                "score": score,
                "decision": decisions[i],
                "reasons": reasons.get(i),
            }
            if feature_records is not None:
                prediction["features"] = feature_records[i]
            predictions.append(prediction)

        latency = (time.perf_counter() - started) * 1000
        with self._stats_lock:
            self.stats.requests += 1
            self.stats.transactions += len(rows)
            self.stats.scored += int(in_scope.sum())
            self.stats.alerts += sum(d in ("review", "priority_review") for d in decisions)
            self.stats.priority_alerts += sum(d == "priority_review" for d in decisions)
            self.stats.latencies_ms.append(latency)
        summary = {
            "model_version": self.model_version,
            "history_step": history_step,
            "history_updated": update_history,
            "latency_ms": round(latency, 3),
        }
        return predictions, summary

    def score_features(self, rows: list[dict]) -> list[float]:
        frame = self.model_frame(pd.DataFrame(rows))
        return self.predict_scores(frame).tolist()
