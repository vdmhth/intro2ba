# Limitations and future work

| Risk to interpretation | Next check |
|---|---|
| PaySim simulates transfers and withdrawals. E-commerce fulfilment, customer abandonment and chargebacks are unobserved. | Run a shadow pilot on checkout events with outcome follow-up. Audit all payment types for emerging fraud. |
| The [generator](../synthetic_data_methodology.md) uses labels and future account membership. | Generate context prospectively and rerun Base and Full at matched capacity. Preserve this snapshot for comparison. |
| Tied hourly steps rely on source row order. | Collect event timestamps and test sensitivity to within-hour ordering. |
| The split comparison inspected aggregate class patterns across time. | Reserve an additional untouched future window before making deployment claims. |
| The score has no demonstrated probability calibration. | Assess calibration with independent labelled scores before pricing individual interventions. |
| KPI targets were derived retrospectively and costs are illustrative. | Estimate friction, recoveries, analyst time and queue delay from observed operations. |
| Drift experiments use replay and assume timely outcomes. | Track label maturity and test triggers under realistic chargeback delays. |

A future comparison should retain the current model and reports as a separate baseline. Threshold changes require fresh validation and monitoring checks.
