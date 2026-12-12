# Known limitations and remaining Evaluation work

This document distinguishes completed experiments from work that still requires
additional data, business decisions, or coordination with other project members.

## 1. Experiments completed with current artifacts

- Five model families have Base/Full Validation benchmark results.
- A LightGBM Full imbalance experiment compares none, class weighting,
  undersampling and SMOTE.
- Rule-based Validation results are available for `isFlaggedFraud`,
  an amount cutoff, and their combined rule.
- Validation error summaries are available by transaction type and amount band.
- Threshold candidates and alert-budget results are available.
- Existing CatBoost holdout results cover Validation, Test and Stream.

## 2. Remaining technical limitations

- **Incomplete imbalance grid:** current four-strategy comparison covers
  LightGBM Full only. A comparable grid across other model families and feature
  sets has not been established. Resampling must be applied to training data only.
- **Row-level error analysis:** committed aggregate files do not provide a
  complete investigation table with transaction identifiers, timestamps,
  actual labels, predictions and scores.
- **Error cross-analysis:** amount-band and transaction-type summaries exist
  separately; a validated amount-by-type breakdown is not yet available.
- **Probability calibration:** calibration curves and Brier score require
  row-level validation scores and labels.
- **ROC and PR curves:** full curve analysis requires row-level scores and labels;
  aggregate metrics alone are insufficient.
- **Threshold policy:** a two-tier block/review policy requires an approved
  operational risk appetite and analyst-capacity assumptions.
- **Reproducibility:** the full transaction dataset is not versioned in Git.
  Reproduction requires the group to provide the correct local source dataset
  and environment.

## 3. Business assumptions not yet approved

- False-positive review cost per alert.
- Fraction of missed fraud amount that becomes an unrecovered loss.
- Operational alert capacity per hour or day.
- Final acceptance thresholds for precision, recall and missed fraud amount.

Until these assumptions are agreed, no monetary cost ranking or production
service-level claim should be made.

## 4. Data and model validity risks

The selected Full feature set includes generated contextual variables that were
conditionally generated using simulated fraud labels. This creates a
target-leakage or shortcut-learning risk. The [account audit](../synthetic_data_methodology.md) identifies 9,250 training rows exposed to future pool membership.

Full-feature performance must therefore be presented as experimental performance
on the current synthetic dataset, not as expected real-world production performance.
Source-derived Base results should be reported alongside Full results.

The `isFlaggedFraud` baseline generated zero alerts on the current Validation
split. Its semantics and availability at decision time must be verified before
interpreting it as a useful operational rule.

## 5. Coordination with other workstreams

Deployment implementation, live deployment verification, monitoring integration,
golden-set ownership and drift/performance trigger approval belong to the
deployment and MLOps workstream. Evaluation requires a documented prediction
interface and monitoring contract before it can validate the integrated system.
