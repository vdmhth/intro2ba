# Cross-model comparison on Validation

## Scope and method

This table consolidates the committed benchmark JSONs for CatBoost, LightGBM,
XGBoost, TabM and TabICL. The benchmark scope is `TRANSFER` + `CASH_OUT`,
with 417,316 validation rows and 556 fraud cases. For each model and feature
set (`base`, `full`), the row with the highest Average Precision is selected.
Precision, Recall, alert count, missed-fraud-amount share and threshold are
then read at the saved 1,000-alert operating budget.

See `reports/evaluation/model_comparison.csv` for the machine-readable table.
The 1,000 value is a target budget; actual alert counts differ slightly because
the saved threshold is applied to the score distribution.

## Findings

- CatBoost Full has the highest Full-feature Average Precision (0.5344), with
  0.5899 recall and 0.3316 precision at 989 alerts.
- TabM Full has the lowest missed-fraud-amount share (13.14%) among these
  Full-feature rows, while its Average Precision is lower (0.4591).
- TabICL Base has the highest Base-feature Average Precision (0.3875).
- Full features improve Average Precision over Base for all five benchmarked
  model families.
- The model that leads on Average Precision is not necessarily the one that
  minimizes missed fraud amount at the selected alert budget.

## Limitations

These are validation comparisons, not a fresh test-set comparison. The model
thresholds are independently selected to meet the alert budget; raw score
thresholds must not be compared as if probabilities were calibrated across
models. The synthetic contextual fields were generated conditional on the
fraud label, so the Full-feature advantage may reflect generator assumptions
and shortcut learning. Treat it as experimental synthetic-data performance,
not production-grade expected performance.

The [cost comparison](../../reports/evaluation/cost_analysis.md) uses simulated false-alarm costs and loss fractions. The team has no approved monetary estimates.
