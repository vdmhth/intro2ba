# Evaluation task status — Dương

This summary covers the evaluation artifacts and the subsequent cost analysis.

| Plan task | Status | Evidence / remaining gap |
|---|---|---|
| Cost matrix | Scenarios complete | [Nine cost scenarios](../../reports/evaluation/cost_analysis.md) compare fixed policies. Evaluation metrics support false-positive review cost and missed-fraud loss fraction. Business-approved cost assumptions are still unavailable, so no monetary total is claimed. |
| Evaluation metrics | Implemented | Precision, Recall, F1, specificity, alert rate, missed-fraud amount/share, Average Precision and ROC-AUC are supported. |
| Rule-based baseline | Run on Validation | `rule_baselines_validation.csv` contains `isFlaggedFraud`, amount-cutoff and combined-rule results. The amount cutoff detects 230/556 fraud cases (41.37% recall), but generates 44,722 alerts with approximately 0.51% precision. `isFlaggedFraud` produces no alerts on this validation split. |
| Class-imbalance experiment | Partial | Four LightGBM Full strategies were evaluated on the same Validation split: none, class weight, undersampling and SMOTE. Class weight achieved the highest AP (0.4333). This is not a complete grid across all model families and feature sets. |
| Model comparison | Implemented on Validation | Five model families have Base/Full benchmark artifacts. Consolidated results are in `reports/evaluation/model_comparison.csv` and `all_model_benchmarks.csv`. |
| Model configuration handoff | Implemented | CatBoost Full configuration and input columns are recorded in `models/model.json`; model artifacts are included in the branch. |
| Threshold analysis | Partial | Validation alert-budget thresholds are available. A business-approved two-tier block/review policy and probability calibration evidence are not available. |
| Test evaluation | Existing result; do not rerun | CatBoost Full Test metrics are recorded in the existing holdout artifacts. Preserve the one-time holdout principle. |
| Error analysis | Partially implemented | Validation errors are summarized by transaction type and amount band. CASH_OUT has 134 missed fraud cases and TRANSFER has 94. Row-level case investigation and amount-by-type cross-analysis remain unavailable in the committed aggregates. |
| MLOps handoff | Partial | Evaluation artifacts and model metadata are available. Deployment integration, golden-set ownership and approved monitoring triggers require coordination with the MLOps workstream. |
| Evaluation report | Draft available | Markdown report, PDF, CSV outputs and dashboard are available. Cost assumptions, KPI targets and operational risk policy still require group approval. |

## Key experiment findings

- The LightGBM Full imbalance experiment evaluated four strategies.
- Class weighting achieved the highest Average Precision among those four runs:
  0.4333, compared with 0.2336 (none), 0.3070 (undersampling), and 0.3585 (SMOTE).
- The amount-cutoff rule baseline achieved 41.37% recall but generated 44,722 alerts
  at approximately 0.51% precision. This is a reference baseline, not an operational recommendation.
- The `isFlaggedFraud` rule generated zero alerts on the current Validation split.
- Error analysis identified 134 missed CASH_OUT fraud cases and 94 missed TRANSFER
  fraud cases.

## Important interpretation constraints

- The imbalance experiment covers LightGBM Full only; do not describe it as a
  complete multi-model imbalance benchmark.
- Full-feature results have a target-leakage / shortcut-learning risk because
  generated contextual fields were conditionally created using fraud labels.
- Proposed KPIs are discussion targets, not approved business SLAs.
- Test results must not be used for further model or threshold tuning.
- Do not claim monetary cost without approved business assumptions.
