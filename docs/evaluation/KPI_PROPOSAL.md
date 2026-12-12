# Proposed KPI for Payment Fraud Detection (draft for group approval)

## Objective
Detect a useful share of fraud while keeping the investigation queue within
analyst capacity and limiting the value of fraud that passes undetected.

## Validation acceptance criteria
- Alert volume: no more than 1,000 alerts on the defined Validation split.
- Average Precision (PR-AUC): at least 0.50.
- Recall: at least 58%.
- Precision: at least 30%.
- Missed fraud amount fraction: no more than 15%.

## Why these numbers

See the [capacity calculation](../business_understanding.md) and [sensitivity results](../../reports/evaluation/cost_analysis.md) for the operational implications.
They are anchored to the existing full-feature CatBoost Validation result:
AP 0.5344; 989 alerts; precision 33.16%; recall 58.99%; missed fraud amount
share 13.73%. Targets are rounded and slightly conservative. This makes the
criteria measurable and achievable for the current project baseline, but they
are not claimed to be industry standards.

## Test reporting gate
Once the Validation threshold and model are frozen, report Test exactly once.
Current handoff Test: AP 0.6329; 824 alerts; precision 52.31%; recall 60.53%;
missed fraud amount share 9.89%. These are observed results, not tuning targets.

## Stream monitoring
Track precision, recall (when labels mature), alert rate, missed-fraud amount
share, and data drift separately. Stream distribution differs from Validation
and Test, so define alert capacity per hour/day and analyst staffing before
setting a hard stream alert-count KPI.

## Governance
The selected full feature set includes six synthetic context variables generated
conditionally on fraud labels. Treat this as a limitation and do not describe
the reported result as expected real-world production performance. The group
should compare against source-only features and validate on independently
generated data before making a production claim.
