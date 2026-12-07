"""Create evaluation tables and a concise report from existing Modeling JSON."""
from __future__ import annotations
import csv, json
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
            "feature_set": item.get("feature_set"),
            "average_precision": item.get("average_precision"),
            "fit_seconds": item.get("fit_seconds"),
            "validation_predict_seconds": item.get("validation_predict_seconds"),
            "single_row_median_ms": item.get("single_row_median_ms"),
            "iterations": item.get("settings", {}).get("iterations"),
            "depth": item.get("settings", {}).get("depth"),
        }
        for budget, metrics in item.get("by_alert_budget", {}).items():
            for k, v in metrics.items():
                row[f"budget_{budget}_{k}"] = v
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
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def make_report(out_dir, holdout_rows, benchmark_rows=None, option_rows=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "holdout_metrics.csv", holdout_rows)
    if benchmark_rows: write_csv(out / "catboost_benchmark.csv", benchmark_rows)
    if option_rows: write_csv(out / "option_a_validation.csv", option_rows)

    full = {(r["period"]): r for r in holdout_rows if r["feature_set"] == "full"}
    val, test, stream = (full.get(x, {}) for x in ("validation", "test", "stream"))
    lines = [
        "# Evaluation report — existing Modeling artifacts", "",
        "This report is generated from committed JSON aggregates; it does not retrain models.", "",
        "## Current CatBoost full-feature handoff", "",
        "| Period | Rows | Fraud | Alerts | Precision | Recall | AP | Missed fraud amount share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in (("Validation", val), ("Test", test), ("Stream", stream)):
        if r:
            lines.append(
                f"| {name} | {r.get('rows','')} | {r.get('frauds','')} | {r.get('alerts','')} "
                f"| {r.get('precision',0):.3%} | {r.get('recall',0):.3%} "
                f"| {r.get('average_precision',0):.4f} | {r.get('missed_fraud_amount_fraction',0):.2%} |"
            )
    lines += [
        "", "## Proposed KPI (team discussion draft)", "",
        "- Validation alert budget: at most 1,000 alerts on the stated validation period.",
        "- Validation average precision: at least 0.50.",
        "- Validation recall: at least 0.58.",
        "- Validation precision: at least 0.30.",
        "- Validation missed-fraud-amount share: at most 15%.",
        "- Test is a one-time final check after the threshold is frozen on Validation; do not tune on Test.",
        "- Stream is monitored separately because prevalence and volume differ; do not apply the same raw alert-count cap without a capacity/time-window definition.",
        "", "These are proposed, baseline-anchored project KPIs, not approved business SLAs. They are chosen to be measurable against the current handoff and must be ratified by the team.",
        "", "## Cost model", "",
        "Total cost = FP × review_cost_per_FP + missed_fraud_amount × loss_fraction.",
        "The repository's Option A report records `false_alert_cost: null`; therefore no total monetary cost is claimed. The loss fraction is a policy assumption, not an observed fact. Obtain review cost and fraud recovery/loss assumptions from the team before reporting a monetary total.",
        "", "## Key caveat", "",
        "The repository README states that six context fields in the selected full-feature model were generated conditionally on simulated fraud labels. This creates a target-leakage / shortcut-learning risk. Report the full-feature result as synthetic-data experimental performance, not production-grade expected performance. Compare with source-derived-only features.",
        "", "## Limitations", "",
        "Aggregate JSONs do not contain row-level scores, labels, transaction identifiers, or full confusion-matrix predictions. This report cannot independently reproduce curves, calibration, error-by-type, threshold sweeps beyond saved budget points, or rule-baseline results.",
    ]
    (out / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")

def plot_holdout(out_dir, holdout_rows):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    out = Path(out_dir)
    full = [r for r in holdout_rows if r["feature_set"] == "full"]
    if not full: return
    names = [r["period"].title() for r in full]
    for metric, title, filename in [
        ("precision", "Precision by period", "precision_by_period.png"),
        ("recall", "Recall by period", "recall_by_period.png"),
        ("average_precision", "Average precision by period", "average_precision_by_period.png"),
        ("missed_fraud_amount_fraction", "Missed fraud amount share", "missed_fraud_amount_share.png"),
    ]:
        vals = [r.get(metric, 0) for r in full]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(names, vals)
        ax.set_title(title); ax.set_ylabel(metric.replace("_", " "))
        if "fraction" in metric or metric in ("precision", "recall"): ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=.25)
        fig.tight_layout(); fig.savefig(out / filename, dpi=160); plt.close(fig)
