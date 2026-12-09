"""Monitor replay logs: rolling performance, data and prediction drift, and retraining triggers.

Outputs in reports/monitoring/:
- daily_<scenario>.csv           daily counts, rolling precision/recall, PSI per feature, trigger status
- phases_<scenario>.csv          performance per stream phase
- monitoring_summary.json        headline numbers and the first trigger per scenario
- trigger_config.json            thresholds used by the triggers
- monitoring_overview.png        rolling recall/precision, daily alerts and drift by scenario
- psi_heatmap_<scenario>.png     PSI per feature and day
- evidently/<scenario>_<phase>.html   Evidently data drift + classification report vs validation
Also app/dashboard/sample/review_queue.parquet: the alerts of the drift scenario for the dashboard.

    python -m scripts.run_monitoring --logs data/stream/replay_natural.parquet data/stream/replay_drift.parquet
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.fraud.features.transactions import CATEGORICAL_FEATURES  # noqa: E402
from src.fraud.monitoring.drift import psi, psi_table  # noqa: E402
from src.fraud.monitoring.performance import phase_performance, windowed_performance  # noqa: E402
from src.fraud.monitoring.triggers import DEFAULT_TRIGGERS, evaluate_triggers, summarise  # noqa: E402

STATUS_COLORS = {"ok": "#2e7d32", "warning": "#f9a825", "threshold_review": "#ef6c00", "retrain": "#c62828"}
SCENARIO_COLORS = {"natural": "#1f77b4", "drift": "#d62728", "control": "#7f7f7f"}


def clean_json(value):
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else float(value)
    return value


def feature_frame(log: pd.DataFrame, columns) -> pd.DataFrame:
    frame = log[[f"f_{column}" for column in columns]].copy()
    frame.columns = list(columns)
    return frame


def evidently_report(reference, current, columns, target: Path, threshold: float) -> str | None:
    """One Evidently report per period: data drift of the model inputs and classification quality.

    ``reference`` is the validation sample (features, score, label), the out-of-sample period on
    which the alert threshold was chosen.
    """
    try:
        from evidently import BinaryClassification, DataDefinition, Dataset, Report
        from evidently.presets import ClassificationPreset, DataDriftPreset
    except ImportError as error:
        warnings.warn(f"Evidently is not available ({error}); skipping HTML reports")
        return None
    categorical = [column for column in columns if column in CATEGORICAL_FEATURES]
    numerical = [column for column in columns if column not in CATEGORICAL_FEATURES]
    with_labels = current["isFraud"].nunique() == 2
    definition = DataDefinition(
        numerical_columns=numerical + ["score"],
        categorical_columns=categorical,
        classification=[BinaryClassification(target="isFraud", prediction_probas="score", pos_label=1)]
        if with_labels else None,
    )

    def as_dataset(frame):
        frame = frame[columns + ["isFraud", "score"]].copy()
        for column in categorical:
            frame[column] = frame[column].astype("string").fillna("__missing__").astype(str)
        frame["isFraud"] = frame["isFraud"].astype(int)
        return Dataset.from_pandas(frame, data_definition=definition)

    presets = [DataDriftPreset(columns=columns + ["score"])]
    if with_labels:
        presets.append(ClassificationPreset(probas_threshold=threshold))
    snapshot = Report(presets).run(current_data=as_dataset(current), reference_data=as_dataset(reference))
    target.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(target))
    return str(target)


def plot_overview(results: dict, config: dict, path: Path):
    figure, axes = plt.subplots(4, 1, figsize=(12, 13), sharex=True)
    perf = config["performance"]
    for scenario, result in results.items():
        daily = result["daily"]
        color = SCENARIO_COLORS.get(scenario, None)
        x = daily["first_step"]
        axes[0].plot(x, daily["rolling_recall"], marker="o", color=color, label=f"{scenario}")
        axes[1].plot(x, daily["rolling_precision"], marker="o", color=color, label=f"{scenario}")
        axes[2].plot(x, daily["alerts"], marker="o", color=color, label=f"{scenario}")
        axes[3].plot(x, daily["drifted_feature_count"], marker="o", color=color, label=f"{scenario}")
        for ax_index, column in ((0, "rolling_recall"), (1, "rolling_precision")):
            for status in ("warning", "threshold_review", "retrain"):
                hit = daily["status"] == status
                axes[ax_index].scatter(x[hit], daily.loc[hit, column], s=90, facecolors="none",
                                       edgecolors=STATUS_COLORS[status], linewidths=2)
    axes[0].axhline(perf["recall_warning"], ls="--", color="#f9a825", label="recall warning (KPI 58%)")
    axes[0].axhline(perf["recall_retrain"], ls="--", color="#c62828", label="recall retrain floor")
    axes[1].axhline(perf["precision_warning"], ls="--", color="#f9a825", label="precision KPI 30%")
    axes[1].axhline(perf["precision_threshold_review"], ls="--", color="#ef6c00", label="threshold review")
    axes[2].axhline(config["capacity"]["daily_alert_capacity"], ls="--", color="#c62828", label="daily capacity")
    axes[3].axhline(config["data_drift"]["min_drifted_features"], ls="--", color="#c62828",
                    label="dataset drift")
    titles = ("Rolling 3-day recall", "Rolling 3-day precision", "Alerts per day",
              "Monitored features with PSI >= 0.25")
    for axis, title in zip(axes, titles):
        axis.set_title(title, loc="left", fontsize=11)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8, loc="best")
    first = next(iter(results.values()))["daily"]
    for phase, part in first.groupby("phase", sort=False):
        for axis in axes:
            axis.axvspan(part["first_step"].min(), part["last_step"].max(), alpha=0.04,
                         color={"normal": "green", "data_drift": "orange", "concept_drift": "red"}.get(phase, "grey"))
        axes[0].text(part["first_step"].min() + 2, 0.04, phase, fontsize=9, color="#555",
                     transform=axes[0].get_xaxis_transform())
    axes[-1].set_xlabel("Step (hour) at start of daily window")
    figure.suptitle("Stream monitoring: performance, alert volume and data drift (circles = trigger status)",
                    fontsize=12)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_heatmap(psi_frame: pd.DataFrame, daily: pd.DataFrame, scenario: str, path: Path):
    figure, axis = plt.subplots(figsize=(12, 5))
    values = psi_frame.T.to_numpy(dtype=float)
    image = axis.imshow(np.clip(values, 0, 1), aspect="auto", cmap="Reds", vmin=0, vmax=1)
    axis.set_yticks(range(len(psi_frame.columns)), psi_frame.columns, fontsize=8)
    axis.set_xticks(range(len(daily)), [f"{step}\n{phase[:6]}" for step, phase in
                                        zip(daily["first_step"], daily["phase"])], fontsize=7)
    for (row, column), value in np.ndenumerate(values):
        axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=6,
                  color="white" if value > 0.5 else "black")
    figure.colorbar(image, label="PSI (clipped at 1)")
    axis.set_title(f"PSI by feature and day vs training reference — {scenario} stream", loc="left")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/monitoring"))
    parser.add_argument("--reference", type=Path, default=Path("models/reference_train.parquet"))
    parser.add_argument("--validation", type=Path, default=Path("models/reference_validation.parquet"))
    parser.add_argument("--serving", type=Path, default=Path("models/serving.json"))
    parser.add_argument("--evidently-scenarios", nargs="*", default=["drift"],
                        help="Scenarios that get Evidently HTML reports (about 4 MB each per phase)")
    parser.add_argument("--evidently-rows", type=int, default=30_000)
    parser.add_argument("--queue-scenario", default="drift", help="Scenario whose alerts feed the dashboard sample")
    parser.add_argument("--queue-sample", type=Path, default=Path("app/dashboard/sample/review_queue.parquet"))
    args = parser.parse_args()

    serving = json.loads(args.serving.read_text(encoding="utf-8"))
    columns = serving["input_columns"]
    threshold = serving["thresholds"]["review"]
    start_step = serving["periods"]["test_end"] + 1
    config = DEFAULT_TRIGGERS
    reference = pd.read_parquet(args.reference)
    validation = pd.read_parquet(args.validation)
    categorical = [column for column in columns if column in CATEGORICAL_FEATURES]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results, summary = {}, {"trigger_config": "trigger_config.json", "scenarios": {}}
    for path in args.logs:
        log = pd.read_parquet(path)
        scenario = str(log["scenario"].iat[0]) if "scenario" in log else path.stem
        scored = log[log["in_scope"]].copy()
        daily = windowed_performance(log, start_step=start_step, window_steps=config["window_steps"],
                                     rolling_windows=config["rolling_windows"])
        scored["window"] = (scored["step"] - start_step) // config["window_steps"]
        features = feature_frame(scored, columns)
        psi_rows, score_psi = [], []
        for window in daily["window"]:
            mask = (scored["window"] == window).to_numpy()
            if mask.sum() < config["data_drift"]["min_rows"]:
                psi_rows.append({column: np.nan for column in columns})
                score_psi.append(np.nan)
                continue
            psi_rows.append(psi_table(reference, features[mask], columns, categorical))
            score_psi.append(psi(validation["score"], scored.loc[mask, "score"]))
        psi_frame = pd.DataFrame(psi_rows, index=daily.index)
        triggers = evaluate_triggers(daily, psi_frame, pd.Series(score_psi, index=daily.index), config)
        trigger_columns = [column for column in triggers.columns if column not in daily.columns]
        daily_full = pd.concat([daily, triggers[trigger_columns], psi_frame.add_prefix("psi_")], axis=1)
        daily_full.to_csv(args.output_dir / f"daily_{scenario}.csv", index=False)
        phases = phase_performance(log)
        phase_psi = []
        for phase in phases["phase"]:
            mask = (scored["phase"] == phase).to_numpy()
            phase_psi.append(psi_table(reference, features[mask], columns, categorical))
        phases = pd.concat([phases, pd.DataFrame(phase_psi).add_prefix("psi_")], axis=1)
        phases.to_csv(args.output_dir / f"phases_{scenario}.csv", index=False)
        plot_heatmap(psi_frame, daily, scenario, args.output_dir / f"psi_heatmap_{scenario}.png")
        results[scenario] = {"daily": daily_full}

        html = []
        if scenario in args.evidently_scenarios:
            rng = np.random.default_rng(0)
            val_rows = validation.iloc[rng.choice(len(validation), min(args.evidently_rows, len(validation)),
                                                  replace=False)]
            for phase in phases["phase"]:
                part = scored[scored["phase"] == phase]
                if len(part) > args.evidently_rows:
                    part = part.iloc[np.sort(rng.choice(len(part), args.evidently_rows, replace=False))]
                current = feature_frame(part, columns).reset_index(drop=True)
                current["isFraud"] = part["isFraud"].to_numpy()
                current["score"] = part["score"].to_numpy()
                written = evidently_report(val_rows, current, columns,
                                           args.output_dir / "evidently" / f"{scenario}_{phase}.html", threshold)
                if written:
                    html.append(written)
        if scenario == args.queue_scenario:
            # Alerts only, so the deployed dashboard can show a realistic queue without the full log.
            queue = scored[scored["decision"].isin(["review", "priority_review"])].drop(columns="window")
            args.queue_sample.parent.mkdir(parents=True, exist_ok=True)
            queue.to_parquet(args.queue_sample, index=False)
            print(f"Wrote {len(queue)} alerts to {args.queue_sample}")
        latency = log.groupby("batch")[["server_latency_ms", "round_trip_ms"]].first()
        rows_per_batch = log.groupby("batch").size()
        summary["scenarios"][scenario] = {
            "log": path.name,
            "transactions": int(len(log)),
            "scored": int(len(scored)),
            "phases": phases[["phase", "first_step", "last_step", "scored", "frauds", "alerts",
                              "frauds_detected", "precision", "recall", "missed_amount_share",
                              "average_precision"]].round(4).to_dict("records"),
            "triggers": summarise(triggers),
            "latency": {
                "batches": int(len(latency)),
                "median_rows_per_batch": float(rows_per_batch.median()),
                "server_ms_per_batch_p50": float(latency["server_latency_ms"].median()),
                "server_ms_per_batch_p95": float(latency["server_latency_ms"].quantile(0.95)),
                "server_ms_per_transaction": float(latency["server_latency_ms"].sum() / len(log)),
            },
            "evidently_reports": [Path(item).relative_to(args.output_dir).as_posix() for item in html],
        }
        print(f"{scenario}: {summary['scenarios'][scenario]['triggers']}")

    plot_overview(results, config, args.output_dir / "monitoring_overview.png")
    (args.output_dir / "trigger_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "monitoring_summary.json").write_text(
        json.dumps(clean_json(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Wrote", args.output_dir)


if __name__ == "__main__":
    main()
