# How the six contextual fields were generated

The [generator](../notebooks/data_generation/generate_fake_data.ipynb) enriches existing payments without creating new transactions or changing source labels. The [dictionary](data_dictionary.md) specifies the distributions. The assumptions simulate observable context in a checkout system. They have no external calibration sample.

## Two different sources of optimism

**Transaction labels.** User agent, failed attempts and distance are sampled from different distributions for legitimate and fraudulent rows. A model can recover part of the imposed class separation. A low AUC for any one field does not rule out a combined shortcut.

**Account history.** The generator builds account pools from both endpoints across the entire timeline. An account appearing in both pools receives the smaller age draw and the larger mismatch flag. Thus a future fraud can influence an earlier transaction. The chronological split protects the model fitting order but cannot undo earlier generation decisions.

The overlap audit found **1,254 accounts** already present in training whose first fraud involvement was after step 281. They touched **9,250 training rows** across all transaction types. These counts measure exposure. Estimating how many field values actually changed requires counterfactual draws.

Reproduce the count from the frozen file with `python -m scripts.audit_context_overlap --data data/interim/full_data.parquet.gzip`. Count unique account IDs across both endpoints. Count a training row once even when both endpoints qualify.

## Interpretation and next experiment

On test, CatBoost Base captured 315 of 712 frauds with 244 false alarms. Full captured 431 with 393 false alarms. Each has its own validation cutoff. The difference combines context and queue size. It cannot estimate a causal effect of collecting device or billing data.

Keep Base as the source-only reference. For the next experiment, draw account attributes at first observation from a seeded process independent of future outcomes. Use past events for behavioural features, advance ages with elapsed time and log the generator version and seed. Evaluate a new snapshot at matched alert budgets and report results separately. Such a change requires retraining affected models.

The existing generator creates unseeded random draws. The audited enriched snapshot has SHA-256 `e71eb7c7446b8b4ae9512087b8ed4ae9555547c31a36f44eaca6785761bfd264`. Retain it to reproduce published results.
