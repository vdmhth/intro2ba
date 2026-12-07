# Remaining work requiring data, business decisions, or teammate coordination

The following are intentionally not fabricated in this package.

- **Row-level error analysis:** requires actual prediction file joined to transaction
  identifiers, true labels, amount, transaction type, and timestamps.
- **Rule baseline:** requires the exact train/validation/test splits and a defined
  rule set; do not use `isFlaggedFraud` as a feature if it is a label-derived
  or post-event field. It can be examined as a baseline only after its semantics
  and availability at decision time are verified.
- **Full imbalance grid (None / class weight / undersampling / SMOTE):** training
  code exposes these modes, but the available reports do not prove a complete,
  comparable grid across the same features and validation protocol. Run it on
  train only; never resample validation/test.
- **Threshold calibration / two-tier block-review policy:** requires approved
  business risk appetite and false-positive / false-negative cost assumptions.
  The current model handoff already froze one threshold on Validation.
- **Calibration curves / Brier score / ROC and PR curves:** require row-level
  validation scores and labels; aggregate JSON is insufficient.
- **Cost-based model ranking:** false-positive review cost is null in current
  Option A JSON; monetary total is not identifiable.
- **MLOps handoff:** requires MLOps teammate's interface/monitoring contract and
  the actual deployable prediction output schema.
- **Reproducibility against the full dataset:** the repo states data is not
  versioned. The source parquet/CSV must be placed locally by the group.
