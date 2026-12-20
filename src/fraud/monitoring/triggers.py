"""Retraining and review triggers evaluated on daily monitoring windows.

Thresholds are anchored to the Evaluation KPI proposal
(docs/evaluation/KPI_PROPOSAL.md): recall >= 58%, precision >= 30%, missed
fraud amount <= 15% and at most 1,000 alerts per validation period (about 440
per day). They are a proposal for team approval, not tuned on the stream.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

DEFAULT_TRIGGERS = {
    "window_steps": 24,
    "rolling_windows": 3,
    "persistence_windows": 2,
    "performance": {
        "min_frauds_in_rolling_window": 30,
        "recall_warning": 0.58,
        "recall_retrain": 0.50,
        "precision_warning": 0.30,
        "precision_threshold_review": 0.20,
        "missed_amount_share_warning": 0.15,
        "missed_amount_share_retrain": 0.25,
    },
    "data_drift": {
        "psi_moderate": 0.10,
        "psi_significant": 0.25,
        # Dataset drift: at least this many monitored features with significant PSI in a window.
        "min_drifted_features": 2,
        # Label-free trigger: dataset drift on this many consecutive windows requests retraining.
        "retrain_after_windows": 3,
        # PSI on very small windows is noise (the last stream day has 94 scored rows).
        "min_rows": 500,
        # Reported but not alerted on. On the natural stream these exceed PSI 0.25 every day while
        # recall stays at 0.56-0.67: hour-of-day mix follows PaySim's daily volume curve, and receipts
        # per recipient in 24 hours fall with platform volume, which is about ten times lower after
        # step 400. Volume is tracked separately through alert counts and capacity.
        "excluded_features": ["hour_sin", "hour_cos", "dest_recv_24h"],
    },
    "prediction_drift": {"score_psi_warning": 0.25},
    "capacity": {"daily_alert_capacity": 660},
}


def _run_length(flags: pd.Series) -> pd.Series:
    """Number of consecutive True values ending at each position."""
    runs, count = [], 0
    for flag in flags.fillna(False).astype(bool):
        count = count + 1 if flag else 0
        runs.append(count)
    return pd.Series(runs, index=flags.index)


def evaluate_triggers(daily: pd.DataFrame, psi: pd.DataFrame, score_psi: pd.Series,
                      config: dict | None = None) -> pd.DataFrame:
    """Return one row per window with flags, a status and the reasons behind it.

    ``daily`` comes from ``windowed_performance``; ``psi`` has one column per
    feature and one row per window; ``score_psi`` is the prediction drift per window.
    """
    config = copy.deepcopy(config or DEFAULT_TRIGGERS)
    perf, drift = config["performance"], config["data_drift"]
    persistence = config["persistence_windows"]
    monitored = [column for column in psi.columns if column not in drift["excluded_features"]]

    out = daily[["window", "first_step", "last_step", "phase", "alerts", "rolling_frauds",
                 "rolling_recall", "rolling_precision", "rolling_missed_amount_share"]].copy()
    enough_labels = out["rolling_frauds"] >= perf["min_frauds_in_rolling_window"]
    significant = psi[monitored] >= drift["psi_significant"]
    out["drifted_features"] = significant.apply(lambda row: ",".join(row.index[row]), axis=1).to_numpy()
    out["drifted_feature_count"] = significant.sum(axis=1).to_numpy()
    out["drifted_feature_share"] = significant.mean(axis=1).to_numpy()
    out["max_psi"] = psi[monitored].max(axis=1).to_numpy()
    out["max_psi_feature"] = [row.idxmax() if row.notna().any() else None for _, row in psi[monitored].iterrows()]
    out["drift_evaluated"] = psi[monitored].notna().any(axis=1).to_numpy()
    out["score_psi"] = score_psi.to_numpy()

    flags = pd.DataFrame(index=out.index)
    flags["recall_low"] = enough_labels & (out["rolling_recall"] < perf["recall_retrain"])
    flags["recall_warning"] = enough_labels & (out["rolling_recall"] < perf["recall_warning"])
    flags["missed_amount_high"] = enough_labels & (
        out["rolling_missed_amount_share"] > perf["missed_amount_share_retrain"])
    flags["missed_amount_warning"] = enough_labels & (
        out["rolling_missed_amount_share"] > perf["missed_amount_share_warning"])
    flags["precision_low"] = enough_labels & (out["rolling_precision"] < perf["precision_threshold_review"])
    flags["precision_warning"] = enough_labels & (out["rolling_precision"] < perf["precision_warning"])
    flags["data_drift"] = out["drifted_feature_count"] >= drift["min_drifted_features"]
    flags["feature_drift_warning"] = out["max_psi"] >= drift["psi_significant"]
    flags["prediction_drift"] = out["score_psi"] >= config["prediction_drift"]["score_psi_warning"]
    flags["capacity_exceeded"] = out["alerts"] > config["capacity"]["daily_alert_capacity"]

    performance_retrain = flags["recall_low"] | flags["missed_amount_high"]
    out["performance_retrain_run"] = _run_length(performance_retrain).to_numpy()
    out["data_drift_run"] = _run_length(flags["data_drift"]).to_numpy()

    statuses, reasons = [], []
    for index in out.index:
        row, flag = out.loc[index], flags.loc[index]
        why = []
        status = "ok"
        if row["performance_retrain_run"] >= persistence:
            status = "retrain"
            why.append(f"performance below retrain floor for {row['performance_retrain_run']} windows "
                       f"(recall {row['rolling_recall']:.2f}, missed amount {row['rolling_missed_amount_share']:.2f})")
        if row["data_drift_run"] >= drift["retrain_after_windows"]:
            status = "retrain"
            why.append(f"dataset drift for {row['data_drift_run']} windows ({row['drifted_features']})")
        if flag["precision_low"]:
            status = "retrain" if status == "retrain" else "threshold_review"
            why.append(f"precision {row['rolling_precision']:.2f} below {perf['precision_threshold_review']:.2f}")
        warnings = [name for name in ("recall_warning", "missed_amount_warning", "precision_warning",
                                      "data_drift", "feature_drift_warning", "prediction_drift",
                                      "capacity_exceeded") if flag[name]]
        if status == "ok" and (warnings or performance_retrain.loc[index]):
            status = "warning"
        if warnings:
            why.append("warnings: " + ", ".join(warnings))
        if not enough_labels.loc[index]:
            why.append("too few labelled frauds for a performance decision")
        if not row["drift_evaluated"]:
            why.append(f"fewer than {drift['min_rows']} scored rows: drift not evaluated")
        statuses.append(status)
        reasons.append("; ".join(why))
    out["status"] = statuses
    out["reasons"] = reasons
    return pd.concat([out, flags.add_prefix("flag_")], axis=1)


def first_trigger(triggers: pd.DataFrame, status: str = "retrain") -> dict | None:
    hits = triggers[triggers["status"] == status]
    if hits.empty:
        return None
    row = hits.iloc[0]
    return {"window": int(row["window"]), "first_step": int(row["first_step"]),
            "phase": row["phase"], "reasons": row["reasons"]}


def summarise(triggers: pd.DataFrame) -> dict:
    counts = triggers["status"].value_counts().to_dict()
    return {
        "windows": int(len(triggers)),
        "status_counts": {key: int(value) for key, value in counts.items()},
        "first_warning": first_trigger(triggers, "warning"),
        "first_threshold_review": first_trigger(triggers, "threshold_review"),
        "first_retrain": first_trigger(triggers, "retrain"),
        "max_psi": float(np.nanmax(triggers["max_psi"])) if triggers["max_psi"].notna().any() else None,
    }
