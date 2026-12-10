# Fraud Detection Evaluation Report

This report summarizes existing experiment artifacts. It does not retrain models.

## 1. CatBoost Full-feature holdout

| Period | Rows | Fraud | Alerts | Precision | Recall | AP | Missed fraud amount share |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 417316 | 556 | 989 | 33.16% | 58.99% | 0.5344 | 13.73% |
| Test | 424920 | 712 | 824 | 52.31% | 60.53% | 0.6329 | 9.89% |
| Stream | 255266 | 3752 | 3321 | 67.54% | 59.78% | 0.6749 | 13.88% |

## 2. Benchmark comparison (Validation)

| Model | Features | AP | Alerts (budget 1000) | Precision | Recall | Missed amount share |
|---|---|---:|---:|---:|---:|---:|
| catboost | base | 0.3652 | 985 | 21.52% | 38.13% | 24.15% |
| catboost | base | 0.3648 | 989 | 21.33% | 37.95% | 24.22% |
| catboost | full | 0.5344 | 989 | 33.16% | 58.99% | 13.73% |
| catboost | full | 0.5325 | 990 | 32.93% | 58.63% | 13.37% |
| lightgbm | base | 0.3448 | 997 | 20.76% | 37.23% | 25.05% |
| lightgbm | full | 0.4814 | 982 | 31.16% | 55.04% | 14.98% |
| xgboost | base | 0.3468 | 999 | 20.72% | 37.23% | 24.25% |
| xgboost | base | 0.3494 | 998 | 21.04% | 37.77% | 24.57% |
| xgboost | full | 0.4771 | 998 | 31.16% | 55.94% | 15.24% |
| xgboost | full | 0.4790 | 996 | 31.12% | 55.76% | 16.14% |
| tabm | base | 0.3319 | 945 | 21.69% | 36.87% | 29.48% |
| tabm | base | 0.3224 | 934 | 22.38% | 37.59% | 27.24% |
| tabm | full | 0.4059 | 981 | 30.38% | 53.60% | 15.73% |
| tabm | full | 0.4591 | 996 | 32.13% | 57.55% | 13.14% |
| tabicl | base | 0.3433 | 986 | 20.89% | 37.05% | 28.03% |
| tabicl | base | 0.3875 | 996 | 23.69% | 42.45% | 24.54% |
| tabicl | full | 0.4581 | 998 | 31.76% | 57.01% | 16.10% |
| tabicl | full | 0.4811 | 987 | 32.42% | 57.55% | 17.28% |

Benchmark results are validation results, not final test results.
The best AP among the supplied configurations should not automatically be interpreted as the best production model.

## 3. Feature engineering and target leakage

The selected CatBoost Full model uses six generated contextual fields that the repository README says were generated conditionally on simulated fraud labels.
This creates a target-leakage / shortcut-learning risk. Full-feature results must be described as synthetic-data experimental performance, not production-grade expected performance.

| Model | Test Recall | Test Precision | Test missed amount share | Stream Recall | Stream Precision | Stream missed amount share |
|---|---:|---:|---:|---:|---:|---:|
| CatBoost Full | 60.53% | 52.31% | 9.89% | 59.78% | 67.54% | 13.88% |
| CatBoost Base | 44.24% | 56.35% | 17.67% | 40.99% | 45.09% | 25.13% |

The raw-derived comparison is important because it excludes the six generated contextual fields.
The saved holdout report records CatBoost and TabICL raw-derived results; consult docs/report/features_and_model.md and the corresponding JSON aggregates for their detailed comparison.

## 4. Proposed project KPIs

- Validation alert budget: at most 1,000 alerts.
- Validation average precision: at least 0.50.
- Validation recall: at least 0.58.
- Validation precision: at least 0.30.
- Validation missed-fraud-amount share: at most 15%.
- Freeze the operating threshold on Validation before the one-time Test evaluation.
- Monitor Stream separately; define a review-capacity time window before setting a Stream alert cap.

These are proposed project discussion targets, not approved business SLAs.

## 5. Cost assumptions

Total cost = false positives * review cost per false positive + missed fraud amount * loss fraction.
The repository records false_alert_cost as null. No total monetary cost is claimed.
The loss fraction is a policy assumption and must be confirmed by the team.

## 6. Limitations

- Aggregate JSON reports do not contain all row-level scores and predictions.
- This report does not independently reproduce calibration curves or threshold sweeps.
- Benchmark metrics are validation-only; holdout metrics are reported separately.
- Target leakage risk prevents treating generated-field performance as production-ready.
- Rule-baseline and operational decisions require their own documented assumptions.
