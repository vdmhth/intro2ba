# Which payments should enter manual review?

The risk team must decide whether to let a payment proceed or ask an analyst to inspect it. Missed fraud exposes the platform to unrecovered losses. Unnecessary reviews delay legitimate orders and consume analyst time. A review flag alone cannot establish how much money the platform saved.

## Population and decision time

The [source audit](../notebooks/cleaning/download_and_clean_data.ipynb) covers 6,362,620 simulated payments, including 8,213 frauds (0.1291%). All observed fraud occurs in TRANSFER or CASH_OUT. Score these two types before execution and maintain recipient history across all five. Route the remaining types outside this model and continue monitoring them for newly observed fraud. PaySim provides a proxy for payment risk. It lacks checkout outcomes and the true cost of frustrating a customer.

## Capacity and targets

Validation spans 54 simulated hours (steps 282–335). The 1,000-alert constraint permits 18.5 decisions per hour on average. For scale, two continuously staffed review seats at six minutes per case would handle 1,080 cases in that window before breaks or arrival spikes. This is an illustrative staffing calculation. The project has no measured staffing or service-time data.

| Validation measure | Proposed target | Management question |
|---|---:|---|
| Alerts | ≤1,000 | Can the team clear the queue? |
| Recall | ≥58% | How many fraud cases reach reviewers? |
| Precision | ≥30% | Do at least three of every ten alerts concern fraud? |
| Missed fraud value share | ≤15% | How much fraud value bypasses the queue? |
| Average precision | ≥0.50 | Does the score rank risky payments well across cutoffs? |

The [KPI proposal](evaluation/KPI_PROPOSAL.md) rounded the observed validation baseline into working targets. Passing these retrospective checks provides a regression baseline. Independent business acceptance requires staffing, loss and customer-impact evidence. The selection rule maximizes captured cases subject to the alert limit. The [cost study](../reports/evaluation/cost_analysis.md) separately tests how that decision depends on the price of a false alarm.

## What to collect in a pilot

Record queue arrival, review time, final disposition, reversals, chargeback date, recoveries and legitimate checkout abandonment. Link each record to the score, model version and applied cutoff. Report realised loss and customer delays only once outcomes mature. See the [review policy](report/business_recommendations.md).
