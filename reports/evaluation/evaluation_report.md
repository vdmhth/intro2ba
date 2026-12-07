# Evaluation report — existing Modeling artifacts

This report is generated from committed JSON aggregates; it does not retrain models.

## Current CatBoost full-feature handoff

| Period | Rows | Fraud | Alerts | Precision | Recall | AP | Missed fraud amount share |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 417316 | 556 | 989 | 33.165% | 58.993% | 0.5344 | 13.73% |
| Test | 424920 | 712 | 824 | 52.306% | 60.534% | 0.6329 | 9.89% |
| Stream | 255266 | 3752 | 3321 | 67.540% | 59.781% | 0.6749 | 13.88% |

## Proposed KPI (team discussion draft)

- Validation alert budget: at most 1,000 alerts on the stated validation period.
- Validation average precision: at least 0.50.
- Validation recall: at least 0.58.
- Validation precision: at least 0.30.
- Validation missed-fraud-amount share: at most 15%.
- Test is a one-time final check after the threshold is frozen on Validation; do not tune on Test.
- Stream is monitored separately because prevalence and volume differ; do not apply the same raw alert-count cap without a capacity/time-window definition.

These are proposed, baseline-anchored project KPIs, not approved business SLAs. They are chosen to be measurable against the current handoff and must be ratified by the team.

## Cost model

Total cost = FP × review_cost_per_FP + missed_fraud_amount × loss_fraction.
The repository's Option A report records `false_alert_cost: null`; therefore no total monetary cost is claimed. The loss fraction is a policy assumption, not an observed fact. Obtain review cost and fraud recovery/loss assumptions from the team before reporting a monetary total.

## Key caveat

The repository README states that six context fields in the selected full-feature model were generated conditionally on simulated fraud labels. This creates a target-leakage / shortcut-learning risk. Report the full-feature result as synthetic-data experimental performance, not production-grade expected performance. Compare with source-derived-only features.

## Limitations

Aggregate JSONs do not contain row-level scores, labels, transaction identifiers, or full confusion-matrix predictions. This report cannot independently reproduce curves, calibration, error-by-type, threshold sweeps beyond saved budget points, or rule-baseline results.