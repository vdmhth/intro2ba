"""Create evaluation tables and a concise report from existing Modeling JSON."""
from __future__ import annotations

import csv
import json
from pathlib import Path


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def flatten_holdout(path):
    obj = load_json(path)
    rows = []
    for item in obj.get("results", []):
        for period in ("validation", "test", "stream"):
            block = item.get(period)
            if not block:
                continue
            rows.append({
                "feature_set": item.get("feature_set"),
                "period": period,
                "threshold": item.get("threshold"),
                **block,
            })
    return rows


def flatten_benchmark(path):
    obj = load_json(path)
    rows = []
    for item in obj.get("results", []):
        row = {
            "model": obj.get("model", Path(path).stem.replace("tabular_benchmark_", "")),
            "feature_set": item.get("feature_set"),
            "average_precision": item.get("average_precision"),
            "fit_seconds": item.get("fit_seconds"),
            "validation_predict_seconds": item.get("validation_predict_seconds"),
            "single_row_median_ms": item.get("single_row_median_ms"),
            "iterations": item.get("settings", {}).get("iterations"),
            "depth": item.get("settings", {}).get("depth"),
        }
        for budget, metrics in item.get("by_alert_budget", {}).items():
            for key, value in metrics.items():
                row[f"budget_{budget}_{key}"] = value
        rows.append(row)
    return rows


def flatten_option_a(path):
    obj = load_json(path)
    rows = []
    for item in obj.get("results", []):
        cfg, val = item.get("config", {}), item.get("validation", {})
        rows.append({
            "model": cfg.get("model"),
            "feature_set": cfg.get("feature_set"),
            "imbalance": cfg.get("imbalance"),
            "threshold": cfg.get("threshold"),
            "average_precision": val.get("average_precision"),
            "precision": val.get("precision"),
            "recall": val.get("recall"),
            "false_alerts": val.get("false_alerts"),
            "missed_frauds": val.get("missed_frauds"),
            "rows": val.get("rows"),
            "frauds": val.get("frauds"),
        })
    return rows


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def pct(value):
    return f"{value:.2%}" if isinstance(value, (int, float)) else ""


def make_report(out_dir, holdout_rows, benchmark_rows=None, option_rows=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    write_csv(out / "holdout_metrics.csv", holdout_rows)
    if benchmark_rows:
        write_csv(out / "all_model_benchmarks.csv", benchmark_rows)
    if option_rows:
        write_csv(out / "option_a_validation.csv", option_rows)

    full = {
        row["period"]: row
        for row in holdout_rows
        if row.get("feature_set") == "full"
    }
    val, test, stream = (
        full.get(period, {}) for period in ("validation", "test", "stream")
    )

    lines = [
        "# Fraud Detection Evaluation Report",
        "",
        "This report summarizes existing experiment artifacts. It does not retrain models.",
        "",
        "## 1. CatBoost Full-feature holdout",
        "",
        "| Period | Rows | Fraud | Alerts | Precision | Recall | AP | Missed fraud amount share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for name, row in (("Validation", val), ("Test", test), ("Stream", stream)):
        if row:
            lines.append(
                f"| {name} | {row.get('rows', '')} | {row.get('frauds', '')} "
                f"| {row.get('alerts', '')} | {pct(row.get('precision'))} "
                f"| {pct(row.get('recall'))} "
                f"| {row.get('average_precision', 0):.4f} "
                f"| {pct(row.get('missed_fraud_amount_fraction'))} |"
            )

    lines += [
        "",
        "## 2. Benchmark comparison (Validation)",
        "",
        "| Model | Features | AP | Alerts (budget 1000) | Precision | Recall | Missed amount share |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for row in benchmark_rows or []:
        lines.append(
            f"| {row.get('model', '')} | {row.get('feature_set', '')} "
            f"| {row.get('average_precision', 0):.4f} "
            f"| {row.get('budget_1000_alerts', '')} "
            f"| {pct(row.get('budget_1000_precision'))} "
            f"| {pct(row.get('budget_1000_recall'))} "
            f"| {pct(row.get('budget_1000_missed_fraud_amount_fraction'))} |"
        )

    lines += [
        "",
        "Benchmark results are validation results, not final test results.",
        "The best AP among the supplied configurations should not automatically be interpreted as the best production model.",
        "",
        "## 3. Feature engineering and target leakage",
        "",
        "The selected CatBoost Full model uses six generated contextual fields that the repository README says were generated conditionally on simulated fraud labels.",
        "This creates a target-leakage / shortcut-learning risk. Full-feature results must be described as synthetic-data experimental performance, not production-grade expected performance.",
        "",
        "| Model | Test Recall | Test Precision | Test missed amount share | Stream Recall | Stream Precision | Stream missed amount share |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    raw_holdout = {}
    for row in holdout_rows:
        raw_holdout[(row.get("feature_set"), row.get("period"))] = row

    for feature_set, label in (("full", "CatBoost Full"), ("base", "CatBoost Base")):
        t = raw_holdout.get((feature_set, "test"), {})
        s = raw_holdout.get((feature_set, "stream"), {})
        lines.append(
            f"| {label} | {pct(t.get('recall'))} | {pct(t.get('precision'))} "
            f"| {pct(t.get('missed_fraud_amount_fraction'))} "
            f"| {pct(s.get('recall'))} | {pct(s.get('precision'))} "
            f"| {pct(s.get('missed_fraud_amount_fraction'))} |"
        )

    lines += [
        "",
        "The raw-derived comparison is important because it excludes the six generated contextual fields.",
        "The saved holdout report records CatBoost and TabICL raw-derived results; consult docs/report/features_and_model.md and the corresponding JSON aggregates for their detailed comparison.",
        "",
        "## 4. Proposed project KPIs",
        "",
        "- Validation alert budget: at most 1,000 alerts.",
        "- Validation average precision: at least 0.50.",
        "- Validation recall: at least 0.58.",
        "- Validation precision: at least 0.30.",
        "- Validation missed-fraud-amount share: at most 15%.",
        "- Freeze the operating threshold on Validation before the one-time Test evaluation.",
        "- Monitor Stream separately; define a review-capacity time window before setting a Stream alert cap.",
        "",
        "These are proposed project discussion targets, not approved business SLAs.",
        "",
        "## 5. Cost assumptions",
        "",
        "Total cost = false positives * review cost per false positive + missed fraud amount * loss fraction.",
        "The repository records false_alert_cost as null. No total monetary cost is claimed.",
        "The loss fraction is a policy assumption and must be confirmed by the team.",
        "",
        "## 6. Limitations",
        "",
        "- Aggregate JSON reports do not contain all row-level scores and predictions.",
        "- This report does not independently reproduce calibration curves or threshold sweeps.",
        "- Benchmark metrics are validation-only; holdout metrics are reported separately.",
        "- Target leakage risk prevents treating generated-field performance as production-ready.",
        "- Rule-baseline and operational decisions require their own documented assumptions.",
        "",
    ]

    (out / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")


def plot_holdout(out_dir, holdout_rows):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    out = Path(out_dir)
    full = [row for row in holdout_rows if row.get("feature_set") == "full"]
    if not full:
        return

    names = [row["period"].title() for row in full]
    for metric, title, filename in [
        ("precision", "Precision by period", "precision_by_period.png"),
        ("recall", "Recall by period", "recall_by_period.png"),
        ("average_precision", "Average precision by period", "average_precision_by_period.png"),
        ("missed_fraud_amount_fraction", "Missed fraud amount share", "missed_fraud_amount_share.png"),
    ]:
        values = [row.get(metric, 0) for row in full]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(names, values)
        ax.set_title(title)
        ax.set_ylabel(metric.replace("_", " "))
        if "fraction" in metric or metric in ("precision", "recall"):
            ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / filename, dpi=160)
        plt.close(fig)
