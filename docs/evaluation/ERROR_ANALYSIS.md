# Fraud error analysis — available aggregates

## Validation at the CatBoost Full 1,000-alert budget

| Transaction type | Fraud cases | Detected | Missed | Recall |
|---|---:|---:|---:|---:|
| TRANSFER | 278 | 184 | 94 | 66.19% |
| CASH_OUT | 278 | 144 | 134 | 51.80% |
| Total | 556 | 328 | 228 | 58.99% |

CASH_OUT has 40 more missed fraud cases than TRANSFER at this operating point.
This is a count-based observation; the available aggregate does not provide
missed amount by transaction type.

The aggregate missed fraud amount on Validation is $104,145,808.49, or 13.73%
of the total fraud amount in that period.

## Test — final holdout aggregate only

The committed CatBoost holdout report records 712 fraud cases, 431 detected
and 281 missed (Recall 60.53%). Missed fraud amount is $117,327,354.19, or
9.89% of fraud amount in Test. The report does not provide a Test breakdown
by transaction type.

## What cannot be concluded

The committed JSON aggregates do not contain row-level predictions, scores,
transaction IDs, or missed-amount-by-type/amount-band breakdowns. Therefore
this report does not invent amount quantiles or identify individual missed
transactions. A complete error analysis needs the original scored validation
rows (and, for Test, the one-time final predictions) with `isFraud`, `type`,
`amount`, and prediction/score columns.
