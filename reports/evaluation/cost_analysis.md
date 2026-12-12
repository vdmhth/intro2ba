# Cost of missed fraud and false alarms

These scenarios use the same simulated units as transaction amounts. The platform has supplied no observed cost per false alarm or recovery rate.

**Cost = false positives × cost per false alarm + missed fraud amount × loss fraction.**

The first term captures incremental friction on legitimate orders. The second assumes a fraction of unflagged fraud value is lost. For comparison we assume all flagged fraud is stopped. Analyst time for true positives, delays and imperfect intervention are omitted. The figures measure scenario exposure. Actual savings require intervention outcomes.

## Illustrative case

Each false alarm costs 1,000 units and 10% of missed value is lost. Base and Full use their own frozen validation cutoffs under a 1,000-alert budget. The 500 and 2,000 alternatives apply only to validation. Compare policies within each period.

| Period | Policy | Alerts | F1 | FPR | False alarm cost | Missed loss | Total |
|---|---|---:|---:|---:|---:|---:|---:|
| validation | Full | 989 | 0.425 | 0.1586% | 661,000 | 10,414,581 | 11,075,581 |
| test | Full | 824 | 0.561 | 0.0926% | 393,000 | 11,732,735 | 12,125,735 |
| stream | Full | 3,321 | 0.634 | 0.4286% | 1,078,000 | 80,481,980 | 81,559,980 |
| validation | Base | 985 | 0.275 | 0.1855% | 773,000 | 18,320,947 | 19,093,947 |
| test | Base | 559 | 0.496 | 0.0575% | 244,000 | 20,954,844 | 21,198,844 |
| stream | Base | 3,411 | 0.429 | 0.7447% | 1,873,000 | 145,698,731 | 147,571,731 |
| validation | Full 500 | 493 | 0.520 | 0.0528% | 220,000 | 14,865,374 | 15,085,374 |
| validation | Full 2000 | 1,995 | 0.299 | 0.3870% | 1,613,000 | 6,558,373 | 8,171,373 |

## When would the preferred queue change?

Compared with Full 500, Full generates 441 more false alarms and reduces missed value by 44,507,930. At 10% loss the two policies break even at 10,093 units per false alarm. Above that price the tighter queue costs less under these assumptions, with lower recall.

The grid varies both inputs independently over wide ranges to expose reversals. Cells show the lowest simulated validation cost among policies with at most 1,000 alerts. Full 2000 is plotted for comparison but exceeds capacity. The selected model stays fixed.

| Loss fraction | 100 per FP | 1,000 per FP | 10,000 per FP |
|---|---|---|---|
| 1% | Full | Full | Full 500 |
| 10% | Full | Full | Full |
| 50% | Full | Full | Full |

![Validation cost sensitivity](cost_sensitivity.png)

Full uses label-conditioned context. Its advantage may shrink or disappear on independent data. See [generation risks](../../docs/synthetic_data_methodology.md).

Rebuild with `python -m scripts.cost_analysis`. Inputs are [holdout metrics](holdout_metrics.csv), [validation benchmarks](../tabular_benchmark_catboost.json) and [model metadata](../../models/model.json). Download [confusion counts](cost_analysis.csv) and [all scenarios](cost_sensitivity.csv).
