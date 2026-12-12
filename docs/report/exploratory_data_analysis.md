# Exploratory findings for the review team

The [source analysis](../../notebooks/eda/eda_kaggle.ipynb) uses all payment types to locate fraud and inspect volume shifts. The comparisons below use TRANSFER and CASH_OUT in steps 1–281. Fraud prevalence in this training population is about 0.191%.

| Evidence | Implication |
|---|---|
| Fraud rates are about 0.50% for TRANSFER and 0.12% for CASH_OUT. | Include type and review detection separately by type. |
| Above the upper IQR fence of 634,152.71, fraud reaches 1.082% versus 0.122% elsewhere. | Preserve large payments. Smaller transfers still warrant scoring. |
| First-time recipients account for 62.8% of frauds and 13.9% of legitimate transactions. | Build recipient counts from earlier payments and flag thin history for analysts. |
| Legitimate traffic drops sharply overnight. | Read hourly fraud rates together with traffic counts before allocating staff. |

The [enriched analysis](../../notebooks/eda/eda_merged.ipynb) finds fraud rates of 0.91% beyond 2,000 km and 0.14% at zero distance. Platform labels describe operating systems. The generator assigns these labels and distances using fraud status, so these associations cannot justify blocking a device or geography.

## Why reserve the final period?

From step 400 onward, 9.5% of all payments contain 45.7% of fraud cases. Option A keeps training (1–281), validation (282–335) and test (336–399) before that shift. The stream (400–743) tests queue pressure under changed traffic. The split comparison inspected aggregate labels across periods. The review cutoff was selected on validation and held fixed thereafter.

The distribution of 24-step receipt counts shifts substantially relative to training (PSI 0.88 on validation and 2.01 on stream). Track workload and delayed-label performance alongside distribution change. A changing input alone does not establish declining recall.
