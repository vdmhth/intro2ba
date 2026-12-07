# Team handoff — Evaluation

## Completed in this package
- Reusable metrics and optional cost calculation.
- Parser/export pipeline for existing report JSON schemas.
- Validation/Test/Stream summary, CSV outputs, charts and Markdown report.
- KPI proposal with rationale and governance caveats.
- Unit tests for metric correctness and cost assumptions.

## Ask Modeling
1. Confirm the exact `model_validation_option_a*.json` artifacts intended as the final
   imbalance/model comparison and provide the complete final run outputs.
2. Export row-level `y_true`, `y_score`, `y_pred`, amount, transaction type, step,
   and stable transaction ID for Validation and Test (Test once, after threshold freeze).
3. Confirm whether synthetic context features are allowed in the headline result or
   whether source-only features should be the official baseline.

## Ask Data Engineering
1. Confirm the exact canonical data file/version and checksum.
2. Confirm split boundary semantics and that feature generation is strictly chronological.
3. Confirm `isFlaggedFraud` meaning and whether it is available at scoring time.

## Ask Product / project group
1. Confirm analyst review capacity per time period.
2. Supply average review cost per false alert.
3. Supply estimated unrecovered-loss fraction for missed fraud.
4. Decide whether the system only raises review alerts or can block transactions.
