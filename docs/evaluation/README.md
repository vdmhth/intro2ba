# Evaluation module: integration guide

## What this package completes

1. A reusable evaluation metric module (Precision, Recall, F1, specificity,
   alert rate, TP/TN/FP/FN, AP and ROC-AUC when scikit-learn is available).
2. A cost function that deliberately refuses to invent a monetary total if
   the team has not provided review cost per false alert and fraud loss fraction.
3. Parsing and comparison tables from the current Modeling JSON outputs:
   CatBoost validation/test/stream, CatBoost feature/parameter benchmark, and
   Option A validation runs.
4. A Markdown summary and charts for precision, recall, average precision and
   missed-fraud-amount share.
5. A proposed KPI draft anchored to the current Validation baseline.

## Integration

Copy `src/fraud/evaluation/` to the repository's matching path, then run:

```bash
PYTHONPATH=src python scripts/run_evaluation_report.py   --holdout reports/tabular_holdout_catboost.json   --benchmark reports/tabular_benchmark_catboost.json   --option-a reports/model_validation_option_a.json   --thresholds reports/model_validation_option_a_thresholds.json   --out reports/evaluation
```

The output folder contains CSV tables, Markdown report, and PNG charts.

## Proposed KPI

| KPI | Proposed target | Reason |
|---|---:|---|
| Validation alert count | <= 1,000 | Existing validation selection budget |
| Validation AP | >= 0.50 | Slightly below existing full-feature CatBoost AP 0.5344 |
| Validation recall | >= 58% | Close to existing 59.0% baseline |
| Validation precision | >= 30% | Close to existing 33.2% baseline |
| Validation missed fraud amount share | <= 15% | Existing baseline 13.73% |

Treat these as project acceptance criteria for discussion, not externally validated business SLAs.
Use only Validation for model/threshold selection. Freeze threshold before Test.
Test should be reported once, without retuning.

## Cost matrix

The [sensitivity study](../../reports/evaluation/cost_analysis.md) varies explicit assumptions over nine scenarios. Run `python -m scripts.cost_analysis` to reproduce it.

Use the transparent formula:

`Expected cost = FP * review_cost_per_FP + missed_fraud_amount * loss_fraction`

`review_cost_per_FP` needs analyst time/cost per false alert. `loss_fraction` should
represent the share of missed fraud amount that becomes an actual unrecovered loss.
The current repository has no agreed review-cost value; it records `false_alert_cost`
as null. Cost scenarios remain illustrative until both inputs are measured.

## Interpretation caution

The selected full feature set includes synthetic context fields generated
conditionally on the fraud label (documented by the Modeling handoff README).
This can make the experiment unrealistically easy. Always disclose this limitation
and report source-derived feature results alongside it.
