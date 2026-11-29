# Feature Suggestions

This note, intended for the modelling module, lists the features suggested by the exploratory analysis of the Kaggle data (`notebooks/eda/eda_kaggle.ipynb`) and of the merged data with the synthetic contextual fields (`notebooks/eda/eda_merged.ipynb`). All figures refer to TRANSFER and CASH_OUT transactions within steps 1 to 281, which lie inside the training period under both split options considered. They are exploratory statistics, not estimates of model performance. The final feature set and preprocessing are decided by the modelling module and confirmed on the validation set.

The modelling population must be agreed before training; the EDA focus on TRANSFER and CASH_OUT, where all labelled fraud occurs, does not by itself finalize the deployment scope.

## Inputs and target

- Target: `isFraud`. It is never used as an input.
- Used to build features, not as inputs: `step` (time-based split, `hour` and history features) and `nameDest` (recipient history in training and recipient state in the scoring API).
- Not used: `nameOrig`, `isFlaggedFraud` and the balance columns (see "Excluded variables").

## Features from the transaction data

| Feature | Definition | Main evidence |
|---|---|---|
| `amount_log` | `log1p(amount)` | Amounts above the outlier bound (about 634,000) have a fraud rate of 1.08%, against 0.12% otherwise. |
| `hour` | `step % 24`, assuming step 0 corresponds to midnight | The fraud rate is 28.6–58.5% between 3:00 and 6:00, against 0.06–0.21% between 9:00 and 20:00 (see "Limitations"). |
| `hour_sin`, `hour_cos` | `sin(2π · hour / 24)`, `cos(2π · hour / 24)` | Cyclical encoding of `hour`, so that 23:00 and 0:00 are adjacent. |
| `is_night` | 1 if `hour` is between 1 and 7, otherwise 0 | Covers the hours with a fraud rate of at least 2%. |
| `is_transfer` | 1 if `type` is TRANSFER, otherwise 0 | The fraud rate is 0.50% for TRANSFER and 0.12% for CASH_OUT. If all types are modelled, `type` is one-hot encoded instead. |
| `amount_log_x_transfer` (linear models) | `amount_log * is_transfer` | The CASH_OUT fraud rate is highest in the top amount decile (2.5%), the TRANSFER fraud rate in the smallest (1.2%). |
| `dest_prior_count` | Number of earlier transactions received by the same `nameDest` | The fraud rate is 0.85% with no earlier transaction, against 0.05% with twenty or more (AUC 0.77). |
| `is_new_dest` | 1 if `dest_prior_count` equals 0, otherwise 0 | 62.8% of frauds go to a first-time recipient, against 13.9% of legitimate transactions (AUC 0.74). |
| `dest_steps_since_last` | Steps since the same `nameDest` last received a transaction; missing if none | Highest single-feature AUC among the usable candidates (0.79). |
| `dest_recv_24h` | Number of earlier transactions received by the same `nameDest` in the current and previous 23 steps | The fraud rate is 0.47% with no receipt in this window, against 0.05–0.07% otherwise (AUC 0.73). |

The recipient-history features are correlated with each other (absolute Spearman correlation 0.41 to 0.80). In a diagnostic model with all candidates, permuting `is_new_dest` or `dest_recv_24h` causes no measurable drop in AUC-PR, which does not show that they are redundant for other models or periods; a reduced set can be compared with the full set on the validation set.

## Synthetic contextual fields

The six generated fields are candidate inputs.

| Field | Type | Main evidence |
|---|---|---|
| `user_agent` | Categorical, six values | The fraud rate is 2.32% for Linux and 1.27% for "Others", against 0.191% overall (AUC 0.72, possibly optimistic because encoding and evaluation use the same transactions). |
| `dest_account_age` | Days | Median 257 days in fraudulent transactions, against 591 in legitimate ones (AUC 0.74). |
| `orig_account_age` | Days | Median 357 days, against 600 (AUC 0.66). |
| `distance_to_billing` | Kilometres | The fraud rate is 0.91% above 2,000 km, against 0.14% for local transactions (AUC 0.62). |
| `address_mismatch` | 0 or 1 | The fraud rate is 0.54% with a mismatch, against 0.15% without (AUC 0.59). |
| `failed_attempts` | Non-negative integer; observed range 0 to 4 | The fraud rate is 0.16%, 0.62% and 2.40% for zero, one, and two or more attempts (AUC 0.58). |

In diagnostic gradient-boosting models fitted on steps 1 to 200 and evaluated on steps 201 to 281, the AUC-PR is 0.172 with the transaction-based features, 0.033 with the synthetic fields and 0.297 with both, against a prevalence of 0.0015.

## Notes for preprocessing

- `dest_steps_since_last` is missing for first-time recipients. Tree models with native missing-value support can keep NaN; for linear models, the missing values can be imputed, with `is_new_dest` as the missing indicator.
- `hour`, `hour_sin`/`hour_cos` and `is_night` are alternative representations of the hour, and `is_night` loses detail. A model can start with one of them and compare the alternatives on the validation set.
- With six categories, one-hot encoding is sufficient for `user_agent`. If target encoding is used, it needs out-of-fold encoding so that a row's own label does not enter its encoding.
- Scalers and imputers are fitted on the training set only.

## Computation of history-based features

- Transactions are ordered by `step`, and by original row order within the same step; check `df["step"].is_monotonic_increasing` first.
- Only earlier transactions are used: each feature is computed before the state is updated with the current transaction.
- The history runs over the full timeline, not separately per split. Validation, test and stream transactions continue the state built from all earlier transactions, without a reset at split boundaries and without preloading the transactions of the period being scored.
- All transaction types enter the history, even if the model is trained on TRANSFER and CASH_OUT only.

```python
df["dest_prior_count"] = df.groupby("nameDest").cumcount()
df["is_new_dest"] = (df["dest_prior_count"] == 0).astype(int)
df["dest_steps_since_last"] = df["step"] - df.groupby("nameDest")["step"].shift(1)

# earlier receipts of the same recipient in the current and previous 23 steps
code = df["nameDest"].astype("category").cat.codes.to_numpy().astype(np.int64)
step = df["step"].to_numpy().astype(np.int64)
order = np.lexsort((np.arange(len(df)), code))  # by recipient, then original row order
key = code[order] * 1024 + step[order]           # separates recipients for steps 1 to 743
start = np.searchsorted(key, key - 23, side="left")
counts = np.empty(len(df), dtype=np.int64)
counts[order] = np.arange(len(df)) - start
df["dest_recv_24h"] = counts
```

The window covers 24 hourly steps (the current and the previous 23), not an exact rolling 24 hours. The constant 1024 separates recipient timelines safely for this dataset and the 23-step lookback; this implementation is intended for steps 1 to 743. The scoring API keeps a state per recipient instead: the number of transactions received, the step of the most recent one and the steps of its receipts in the last 24 steps.

## Excluded variables

- **Balance columns** (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`) and any derived variable. Post-transaction balances are not available when a transaction is scored. Pre-transaction balances follow simulator rules: 97.9% of frauds transfer exactly the sender balance, against 0.0% of legitimate transactions. The dataset description also states that these columns must not be used for fraud detection. Details: `eda_kaggle.ipynb`, section "Balance columns: timing and reliability". A comparison model with `amount / oldbalanceOrg` may be reported separately.
- **Matching transfer and cash-out amounts.** 98.3% of fraudulent CASH_OUT transactions have a TRANSFER of the same amount in the same step, against 44 of 1,355,752 legitimate ones. This follows PaySim's fraud mechanism; matching amounts do not establish a linked transaction chain, because the account identifiers do not connect the transactions, and the match can only be computed for CASH_OUT. It can at most be reported in a separate comparison.
- **Aggregates that use future transactions or labels not available at scoring time**, such as a fraud rate per recipient computed over the dataset. Past-only history over the full timeline remains valid.
- **`isFlaggedFraud`**, triggered 16 times in the full data; it can serve as a naive baseline only.

## Signals that cannot be built

The data contain no customer or device identifier, and the team keeps the original account codes, which carry the simulated fraud cases. Because sender codes almost never repeat, velocity and recency are available only as recipient-level proxies (`dest_recv_24h`, `dest_steps_since_last`); time since a recipient last received money is not equivalent to time since a customer's last purchase. A new-device flag and the amount relative to a customer's usual amount cannot be built.

## Limitations

- No fraudulent transaction exceeds 10,000,000 because of a simulation limit, so a model may learn that larger amounts are safe.
- The high fraud rate at night reflects very low legitimate volume at night in the simulation; its strength in real payment data is not established by this analysis.
- The generator samples the synthetic fields conditional on the label only, and their effect sizes are set by its weights, so their contribution reflects the generator's assumptions rather than observed fraud behaviour.
- The time-based recipient features shift across periods, consistent with changes in transaction volume (PSI against steps 1 to 281: `dest_recv_24h` 0.88 in validation and 2.01 in the stream, `dest_steps_since_last` 0.40 and 1.85; hour 0.24 in the stream). Amount, type, `dest_prior_count`, `is_new_dest` (0.010 or less) and the synthetic fields (below 0.001) stay stable. The effect of the shifting features on validation performance can be checked before relying on them.
