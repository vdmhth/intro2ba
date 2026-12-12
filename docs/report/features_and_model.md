# Feature Engineering and Model Development

## Feature Design

The candidate features describe transaction amount and type, time of day, and the recipient's transaction history. Amount is log-transformed and hour is encoded cyclically. Recipient history includes the number of earlier receipts, whether the recipient has received funds before, the time since the latest receipt, and the number of earlier receipts in the current and previous 23 hourly steps.

We compute the history over all transaction types in time order, with original row order resolving equal timestamps. Each row uses only the history available before that transaction. The last-receipt feature is missing on first receipts, which are explicitly marked. A separate configuration adds the six generated contextual fields to measure how much they contribute in the simulation.

## Model Comparison

We compared Logistic Regression, Random Forest, LightGBM, CatBoost, XGBoost, TabM, and TabICLv2. Preprocessing parameters for supervised models were fitted on training data. Earlier LightGBM experiments compared the original class distribution, class weights, random undersampling, and SMOTENC for mixed numeric and categorical features. TabICLv2 used a fixed context of 4,096 labeled training rows for its selected raw-feature configuration.

We evaluated `TRANSFER` and `CASH_OUT` transactions. Train, validation, test, and stream cover steps 1–281, 282–335, 336–399, and 400–743, respectively. Each candidate's operating threshold was chosen on validation to catch the most frauds at a budget of at most 1,000 alerts. The cutoff was held fixed for the later periods. Alert counts therefore vary with the distribution of incoming scores.

## Held-Out Results

| Model and feature set | Period | Alerts | Frauds detected | Precision | Recall | Fraud amount missed |
|---|---|---:|---:|---:|---:|---:|
| CatBoost, with generated fields | Test | 824 | 431 / 712 | 52.3% | 60.5% | 9.9% |
| CatBoost, with generated fields | Stream | 3,321 | 2,243 / 3,752 | 67.5% | 59.8% | 13.9% |
| CatBoost, raw-derived fields | Test | 559 | 315 / 712 | 56.4% | 44.2% | 17.7% |
| CatBoost, raw-derived fields | Stream | 3,411 | 1,538 / 3,752 | 45.1% | 41.0% | 25.1% |
| TabICLv2, raw-derived fields | Test | 552 | 332 / 712 | 60.1% | 46.6% | 19.4% |
| TabICLv2, raw-derived fields | Stream | 2,358 | 1,647 / 3,752 | 69.8% | 43.9% | 22.8% |

The exported CatBoost uses all six generated fields plus the selected transaction features. On the stream, its alert rate rose from 0.19% to 1.30% of in-scope transactions. Average arrivals fell from 12.88 to 9.65 alerts per hour as payment traffic fell. Monitor peak queue size alongside the alert rate. The context fields were generated conditionally on the fraud label, so the observed gain applies to this simulation.

[CatBoost results](../../reports/tabular_holdout_catboost.json) · [TabICLv2 results](../../reports/tabular_holdout_tabicl.json) · [Exported model metadata](../../models/model.json)
