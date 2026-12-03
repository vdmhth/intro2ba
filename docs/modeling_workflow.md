# Feature and Modeling Workflow

## Candidate Features

| Feature | Input and calculation | Missing value handling |
|---|---|---|
| `amount_log` | `log1p(amount)` | Training median |
| `type` | Transaction type | Training categories, with unseen categories encoded as all zeros |
| `hour_sin`, `hour_cos` | Cyclical encoding of `step % 24` | `step` is required |
| `dest_prior_count` | Number of earlier receipts for `nameDest` | Zero for the first receipt |
| `is_new_dest` | Whether the earlier receipt count is zero | Derived from count |
| `dest_steps_since_last` | Hours since the preceding receipt | Training median, with `is_new_dest` marking the first receipt |
| `dest_recv_24h` | Earlier receipts in the current and preceding 23 steps | Zero for an empty window |
| `orig_account_age`, `dest_account_age`, `failed_attempts`, `distance_to_billing` | Numeric contextual fields from the generator | Training median |
| `address_mismatch`, `user_agent` | Categorical contextual fields from the generator | Training categories, with unseen categories encoded as all zeros |
| `dest_amount_24h` | Sum of known amounts received earlier in the current and previous 23 steps | Zero when the window has no known amounts |
| `amount_log_vs_dest_prior_mean` | Current log amount minus `log1p` of the mean of all known earlier amounts received | Training median when either amount is unavailable |
| `dest_cash_out_6h` | Earlier `CASH_OUT` transactions received in the current and previous five steps | Zero for an empty window |
| `dest_steps_since_cash_out` | Steps since the last earlier `CASH_OUT` received | Missing when the recipient has no prior `CASH_OUT` |
| `dest_recv_same_step` | Earlier receipts in the current step, using original row order | Zero when there are no earlier receipts in the step |
| `dest_transfer_recv_24h` | Earlier `TRANSFER` receipts in the current and previous 23 steps | Zero for an empty window |
| `amount_log_vs_dest_prior_max` | Current log amount minus `log1p` of the largest known earlier receipt | Missing when either amount is unavailable |

The `base` set uses transaction features and recipient history. `base_no_history` removes all four history features. `full` adds the six generated fields. The source data has no device identifier for a new-device flag. See the [EDA feature proposal](feature_spec_da.md) for rationale and exclusions.

Select `base_amount_history` or `full_amount_history` to add the two amount history features to the corresponding feature set.
Use `build_features(transactions, include_cash_out_history=True)` to compute the experimental `CASH_OUT` history columns.
Use `build_features(transactions, include_recipient_profile=True)` to compute the experimental recipient profile columns.

Build history over every transaction type in chronological order, using original file order for equal steps. Filter the modeling population and split only after building history. Resampling and fitting the imputer, scaler, encoder, and classifier use training rows only.

## Evaluation Handoff

Run from the repository root. Pass already engineered training rows to the shared function.

```python
from src.fraud.features.transactions import FEATURE_SETS
from src.fraud.models.training import train_model

columns = list(FEATURE_SETS["base"])
pipeline = train_model(
    train_features[columns], y_train, model="logistic", imbalance="weight"
)
fraud_scores = pipeline.predict_proba(validation_features[columns])[:, 1]
```

The supported model names are `logistic`, `random_forest`, and `lightgbm`. Imbalance modes are `none`, `weight`, `undersample`, and `smote`. The last mode uses SMOTENC for mixed feature types. For large datasets, pass a `sampling_strategy` target ratio such as `0.1` to limit resampling. The SMOTE modes need at least one more minority example than `smote_k_neighbors`.

## Validation and Final Export

Use a complete chronological file so history carries across split boundaries. The example uses the EDA's proposed split and the `TRANSFER`/`CASH_OUT` scope. Replace these settings with the boundaries and scope agreed with Eval. LightGBM on macOS requires an available `libomp.dylib`.

```bash
python -m scripts.modeling tune \
    --data data/interim/full_data.parquet.gzip \
    --scope transfer_cash_out --train-end 281 --val-end 335 \
    --output reports/model_validation.json
```

For raw Kaggle data, pass `--feature-sets base base_no_history`. Add `--models logistic` for a smaller initial run. Validation results contain average precision, precision, recall, and counts of false alerts and missed frauds. Set `--false-alert-cost` and `--loss-fraction` to report the agreed cost of false alerts plus the expected share of missed fraudulent amounts. The default threshold of 0.5 is a comparison point. Eval sets the operating threshold.

Use `--importance-repeats 3` to estimate the average-precision drop when each input column is shuffled on a fixed sample of up to 40,000 validation rows. Use `--drop-features` to rerun validation with candidate columns removed. Compare the validation metrics before deciding which columns to keep, especially when two features encode similar information.

Save the chosen result's `config` object as a standalone JSON file and update its `threshold` to the value selected by Eval. Then run the locked configuration against test.

```bash
python -m scripts.modeling finalize \
    --data data/interim/full_data.parquet.gzip \
    --scope transfer_cash_out --train-end 281 --val-end 335 --test-end 399 \
    --config models/selected_config.json --output models/model.joblib
```

The final command fits on train and evaluates on test. It saves the fitted pipeline and a companion `model.json` with the input columns, threshold, model configuration, and test metrics. For deployment, compute history with the same chronological rules and supply the engineered columns to the saved pipeline.

Run the focused checks with `python -m unittest discover -s tests -v`.

## Extended Tabular Benchmark

The benchmark evaluates LightGBM, CatBoost, XGBoost, TabM, and TabICLv2 on the same chronological validation rows. Each run uses the existing LightGBM experiment as the feature and split reference. It evaluates the feature set with and without generated fields, reports metrics at fixed alert budgets, and records local prediction time. Single-row timing starts with engineered features and covers the estimator call, without transaction-history lookup or HTTP overhead.

```bash
python -m pip install catboost==1.2.10 xgboost==3.2.0 tabm==0.0.3 tabicl==2.2.0
python -m scripts.benchmark_tabular catboost --output reports/tabular_benchmark_catboost.json
```

Replace `catboost` and the output filename to select another model. For TabICLv2, save the [classifier checkpoint](https://huggingface.co/jingang/TabICL/blob/main/tabicl-classifier-v2-20260212.ckpt) locally and pass its path with `--checkpoint`. TabICLv2 uses labeled examples drawn only from train, while the supervised models fit the full training period. Use `--device` to select the neural runtime and record the selected device when comparing latency.

### CatBoost Handoff

The holdout comparison selects each candidate and its cutoff from the existing validation results at the 1,000-alert budget. It then reuses the cutoff for test and stream. The later periods can produce a different number of alerts.

```bash
python -m scripts.holdout_tabular catboost \
    --output reports/tabular_holdout_catboost.json --export models/model.joblib
```

Run `python -m scripts.holdout_tabular tabicl --output reports/tabular_holdout_tabicl.json` to evaluate the raw-feature TabICLv2 candidate on the device recorded in the benchmark. For the CatBoost handoff, install `catboost==1.2.10` in the scoring environment, load `model.joblib`, and use `model.json` for `input_columns`, `scope`, and `threshold`. For in-scope transactions, compute the engineered features, take `predict_proba(features)[:, 1]`, and flag scores at or above the cutoff. Keep recipient history from all earlier transaction types, including those outside the scoring scope.
