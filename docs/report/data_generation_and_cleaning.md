# Data generation and cleaning

We combined the [Kaggle transaction file](https://www.kaggle.com/datasets/rupakroy/online-payments-fraud-detection-dataset) with six simulated fields describing platform, account age at either endpoint, address mismatch, failed attempts and billing distance. The [dictionary](../data_dictionary.md) documents their support and generation rules. The class label affects the draws, and account attributes can reflect future labels. We therefore report source-only results alongside enriched results.

## Retention decisions

The [cleaning notebook](../../notebooks/cleaning/download_and_clean_data.ipynb) screened complete records for duplicates, checked identifiers and binary flags, and verified all 743 hourly steps in chronological order. It found no missing fields, duplicate candidates, unexpected transaction types, negative amounts or backward transitions. It retained file order within each hour so recipient history can be reconstructed.

| Measure | Source | After enrichment |
|---|---:|---:|
| Transactions | 6,362,620 | 6,362,620 |
| Fraud labels | 8,213 | 8,213 |
| Zero amounts | 16 | 16 |
| In-scope training amounts above the IQR fence | 120,752 | 120,752 |

Every value in the eleven source columns matched in order. We retained zero amounts because no evidence established an error. All sixteen were frauds, including three training cases. Upper-tail amounts carry risk information, so we retained them and transformed amount with `log1p`. Closing balances arrive after the decision. Opening balances exhibit simulator-specific behaviour. Both remain available for audit and are excluded from scoring.

Structural checks cannot resolve [future account information in the generator](../synthetic_data_methodology.md).
