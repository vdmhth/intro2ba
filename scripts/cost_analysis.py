"""Run python -m scripts.cost_analysis from the repository root."""
import json
from pathlib import Path

import matplotlib
import pandas as pd

from src.fraud.evaluation.metrics import cost_metrics

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/evaluation"
# Independent sensitivity axes in simulated transaction units.
FP_COSTS = (100, 1000, 10000)
LOSS_FRACTIONS = (0.01, 0.10, 0.50)


def operating_points():
    holdout = pd.read_csv(OUT / "holdout_metrics.csv", float_precision="round_trip")
    benchmark = json.loads((ROOT / "reports/tabular_benchmark_catboost.json").read_text())
    model = json.loads((ROOT / "models/model.json").read_text())
    points = []
    for row in holdout.itertuples():
        points.append(dict(period=row.period, policy=row.feature_set.title(), threshold=row.threshold,
                           rows=row.rows, frauds=row.frauds, alerts=row.alerts,
                           tp=row.frauds_detected, fp=row.false_alerts,
                           missed_fraud_amount=row.missed_fraud_amount))
    selected, = [r for r in benchmark["results"] if r["feature_set"] == "full"
                 and r["settings"] == model["settings"] and r["features"] == model["input_columns"]]
    full, = [r for r in points if r["policy"] == "Full" and r["period"] == "validation"]
    for budget, result in selected["by_alert_budget"].items():
        if budget == "1000":
            if (result["threshold"] != model["threshold"] or result["threshold"] != full["threshold"]
                    or result["alerts"] != full["alerts"] or result["frauds_detected"] != full["tp"]
                    or abs(result["missed_fraud_amount"] - full["missed_fraud_amount"]) > 0.01):
                raise ValueError("Benchmark, holdout and model disagree on the review policy")
            continue
        points.append(dict(period="validation", policy=f"Full {budget}", threshold=result["threshold"],
                           rows=benchmark["validation_rows"], frauds=benchmark["validation_frauds"],
                           alerts=result["alerts"], tp=result["frauds_detected"],
                           fp=result["alerts"] - result["frauds_detected"],
                           missed_fraud_amount=result["missed_fraud_amount"]))
    data = pd.DataFrame(points)
    data["fn"] = data.frauds - data.tp
    data["tn"] = data.rows - data.frauds - data.fp
    if (data[["tn", "fp", "fn", "tp", "missed_fraud_amount"]].lt(0).any().any()
            or not data.alerts.eq(data.tp + data.fp).all()
            or data.groupby("period")[["rows", "frauds"]].nunique().gt(1).any().any()):
        raise ValueError("Inconsistent population or confusion counts")
    data["f1"] = 2 * data.tp / (2 * data.tp + data.fp + data.fn)
    data["fpr"] = data.fp / (data.fp + data.tn)
    return data


def sensitivity(points):
    records = []
    for row in points.itertuples():
        for fee in FP_COSTS:
            for fraction in LOSS_FRACTIONS:
                costs = cost_metrics(false_positives=row.fp, missed_fraud_amount=row.missed_fraud_amount,
                                     review_cost_per_fp=fee, loss_fraction=fraction)
                costs.pop("assumptions")
                records.append(dict(period=row.period, policy=row.policy,
                                    review_cost_per_fp=fee, loss_fraction=fraction, **costs))
    return pd.DataFrame(records)


def chart(grid):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for ax, fraction in zip(axes, LOSS_FRACTIONS):
        subset = grid[(grid.period == "validation") & (grid.loss_fraction == fraction)]
        for policy, color in zip(["Base", "Full 500", "Full", "Full 2000"],
                                 ["#58677b", "#098574", "#2459b7", "#bf581b"]):
            s = subset[subset.policy == policy]
            ax.plot(s.review_cost_per_fp, s.total_cost / 1e6, color=color, marker="o",
                    label="Full 1000" if policy == "Full" else policy)
        ax.set(xscale="log", title=f"{fraction:.0%} loss on missed amount", xlabel="Cost per false alarm")
        ax.set_xticks(FP_COSTS, ["100", "1,000", "10,000"])
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Cost (million simulated units)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Validation costs by alert budget  |  Only Full 2000 exceeds capacity")
    fig.savefig(OUT / "cost_sensitivity.png", dpi=160)
    plt.close(fig)


def main():
    points = operating_points()
    grid = sensitivity(points)
    points.to_csv(OUT / "cost_analysis.csv", index=False)
    grid.to_csv(OUT / "cost_sensitivity.csv", index=False)
    chart(grid)
    central = grid[(grid.review_cost_per_fp == 1000) & (grid.loss_fraction == 0.10)]
    table = points.merge(central, on=["period", "policy"], validate="one_to_one")
    lines = ["# Cost of missed fraud and false alarms", "",
             "These scenarios use the same simulated units as transaction amounts. "
             "The platform has supplied no observed cost per false alarm or recovery rate.", "",
             "**Cost = false positives × cost per false alarm + missed fraud amount × loss fraction.**", "",
             "The first term captures incremental friction on legitimate orders. The second assumes "
             "a fraction of unflagged fraud value is lost. For comparison we assume all flagged fraud "
             "is stopped. Analyst time for true positives, delays and imperfect intervention are omitted. "
             "The figures measure scenario exposure. Actual savings require intervention outcomes.", "",
             "## Illustrative case", "",
             "Each false alarm costs 1,000 units and 10% of missed value is lost. "
             "Base and Full use their own frozen validation cutoffs under a 1,000-alert budget. "
             "The 500 and 2,000 alternatives apply only to validation. Compare policies within each period.", "",
             "| Period | Policy | Alerts | F1 | FPR | False alarm cost | Missed loss | Total |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in table.itertuples():
        lines.append(f"| {r.period} | {r.policy} | {r.alerts:,} | {r.f1:.3f} | {r.fpr:.4%} | "
                     f"{r.false_positive_review_cost:,.0f} | {r.false_negative_loss_cost:,.0f} | {r.total_cost:,.0f} |")
    val = points[points.period == "validation"].set_index("policy")
    full, tight = val.loc["Full"], val.loc["Full 500"]
    extra_fp = full.fp - tight.fp
    avoided = tight.missed_fraud_amount - full.missed_fraud_amount
    lines.extend(["", "## When would the preferred queue change?", "",
                  f"Compared with Full 500, Full generates {extra_fp:,} more false alarms and reduces "
                  f"missed value by {avoided:,.0f}. At 10% loss the two policies break even at "
                  f"{0.1 * avoided / extra_fp:,.0f} units per false alarm. Above that price the tighter "
                  "queue costs less under these assumptions, with lower recall.", "",
                  "The grid varies both inputs independently over wide ranges to expose reversals. "
                  "Cells show the lowest simulated validation cost among policies with at most 1,000 alerts. "
                  "Full 2000 is plotted for comparison but exceeds capacity. The selected model stays fixed.", "",
                  "| Loss fraction | 100 per FP | 1,000 per FP | 10,000 per FP |",
                  "|---|---|---|---|"])
    feasible = grid[(grid.period == "validation") & grid.policy.isin(val.index[val.alerts <= 1000])]
    for fraction in LOSS_FRACTIONS:
        matrix = feasible[feasible.loss_fraction == fraction].pivot(
            index="policy", columns="review_cost_per_fp", values="total_cost")
        lines.append(f"| {fraction:.0%} | " + " | ".join(matrix.idxmin().loc[list(FP_COSTS)]) + " |")
    lines.extend(["", "![Validation cost sensitivity](cost_sensitivity.png)", "",
                  "Full uses label-conditioned context. Its advantage may shrink or disappear on independent data. "
                  "See [generation risks](../../docs/synthetic_data_methodology.md).", "",
                  "Rebuild with `python -m scripts.cost_analysis`. "
                  "Inputs are [holdout metrics](holdout_metrics.csv), [validation benchmarks](../tabular_benchmark_catboost.json) "
                  "and [model metadata](../../models/model.json). "
                  "Download [confusion counts](cost_analysis.csv) and [all scenarios](cost_sensitivity.csv)."])
    (OUT / "cost_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
