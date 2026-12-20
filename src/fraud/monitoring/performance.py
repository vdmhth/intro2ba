"""Windowed performance metrics computed from a replay or prediction log."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ALERT_DECISIONS = ("review", "priority_review")


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def window_counts(log: pd.DataFrame) -> dict:
    """Counts for in-scope rows of one window; ratios are derived from these."""
    scored = log[log["in_scope"]]
    fraud = scored["isFraud"].to_numpy(dtype=bool)
    alert = scored["decision"].isin(ALERT_DECISIONS).to_numpy()
    amount = scored["amount"].to_numpy(dtype=float)
    return {
        "scored": int(len(scored)),
        "frauds": int(fraud.sum()),
        "alerts": int(alert.sum()),
        "priority_alerts": int((scored["decision"] == "priority_review").sum()),
        "frauds_detected": int((fraud & alert).sum()),
        "false_alerts": int((~fraud & alert).sum()),
        "fraud_amount": float(amount[fraud].sum()),
        "missed_fraud_amount": float(amount[fraud & ~alert].sum()),
    }


def add_ratios(frame: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    def column(name: str) -> pd.Series:
        return frame[f"{prefix}{name}"]

    frame[f"{prefix}precision"] = [_ratio(a, b) for a, b in zip(column("frauds_detected"), column("alerts"))]
    frame[f"{prefix}recall"] = [_ratio(a, b) for a, b in zip(column("frauds_detected"), column("frauds"))]
    frame[f"{prefix}alert_rate"] = [_ratio(a, b) for a, b in zip(column("alerts"), column("scored"))]
    frame[f"{prefix}fraud_rate"] = [_ratio(a, b) for a, b in zip(column("frauds"), column("scored"))]
    frame[f"{prefix}missed_amount_share"] = [
        _ratio(a, b) for a, b in zip(column("missed_fraud_amount"), column("fraud_amount"))
    ]
    return frame


def windowed_performance(log: pd.DataFrame, *, start_step: int, window_steps: int = 24,
                         rolling_windows: int = 3) -> pd.DataFrame:
    """Daily (by default) counts and ratios, plus a rolling view over several windows."""
    log = log.assign(window=(log["step"] - start_step) // window_steps)
    rows = []
    for window, part in log.groupby("window", sort=True):
        scored = part[part["in_scope"]]
        labels = scored["isFraud"].to_numpy(dtype=int)
        row = {
            "window": int(window),
            "first_step": int(start_step + window * window_steps),
            "last_step": int(start_step + (window + 1) * window_steps - 1),
            "phase": part["phase"].mode().iat[0] if "phase" in part else None,
            "transactions": int(len(part)),
            **window_counts(part),
            "mean_score": float(scored["score"].mean()) if len(scored) else np.nan,
            "average_precision": float(average_precision_score(labels, scored["score"]))
            if 0 < labels.sum() < len(labels) else np.nan,
        }
        rows.append(row)
    frame = add_ratios(pd.DataFrame(rows))
    counts = ["scored", "frauds", "alerts", "frauds_detected", "fraud_amount", "missed_fraud_amount"]
    rolling = frame[counts].rolling(rolling_windows, min_periods=1).sum().add_prefix("rolling_")
    frame = pd.concat([frame, rolling], axis=1)
    return add_ratios(frame, prefix="rolling_")


def phase_performance(log: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for phase, part in log.groupby("phase", sort=False):
        scored = part[part["in_scope"]]
        labels = scored["isFraud"].to_numpy(dtype=int)
        rows.append({
            "phase": phase,
            "first_step": int(part["step"].min()),
            "last_step": int(part["step"].max()),
            **window_counts(part),
            "average_precision": float(average_precision_score(labels, scored["score"]))
            if 0 < labels.sum() < len(labels) else np.nan,
        })
    return add_ratios(pd.DataFrame(rows))
