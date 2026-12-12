# Review policy and operational decisions

Use the following simulation policy only for TRANSFER and CASH_OUT. Retain the exact [model cutoff](../../models/model.json) and [500-alert validation cutoff](../../reports/tabular_benchmark_catboost.json) in code. Scores below are rounded for display.

| Score | Queue decision | Analyst action |
|---|---|---|
| Below 0.172650 | Proceed under existing controls | Sample outcomes to estimate missed fraud. |
| From 0.172650 to below 0.387720 | Standard review | Check recipient history, amount and independent account evidence. |
| At least 0.387720 | Priority review | Inspect first and request corroboration before intervention. |

The priority queue is a subset of all reviews. Of 989 validation alerts, 493 would receive priority and 496 standard review. Priority contains 273 frauds and 220 legitimate orders. Automatic cancellation at this cutoff would affect too many legitimate customers. The separate high-precision validation candidate has no approval for automatic blocking.

## What capacity buys

Expanding review from 493 to 989 alerts catches 55 additional frauds and sends 441 additional legitimate payments to review. Recall rises from 49.10% to 58.99%. The [sensitivity analysis](../../reports/evaluation/cost_analysis.md) quantifies when this trade-off reverses. Keep the existing policy for the demo and revisit capacity using measured handling times and recovery outcomes.

On test, Full flagged 431 frauds and 393 legitimate orders. Flagged cases represented 90.11% of fraud value. The platform would need intervention and recovery records to convert this share into avoided loss.

The in-scope alert rate rose from 0.194% on test to 1.301% on stream. Those windows lasted 64 and 344 hours respectively. Average alerts per hour actually fell from 12.88 to 9.65. Monitor hourly peaks, backlog and response times before changing staffing. Escalate sustained drift for investigation and check performance once labels mature.
