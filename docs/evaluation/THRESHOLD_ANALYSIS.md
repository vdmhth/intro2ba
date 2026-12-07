# Threshold operating-point analysis

The committed CatBoost Full validation benchmark provides three alert-budget
operating points. These are alternative single-threshold configurations, not
a two-threshold block/review policy.

| Validation alert budget | Actual alerts | Score threshold | Precision | Recall | Missed fraud amount share |
|---:|---:|---:|---:|---:|---:|
| 500 | 493 | 0.387720 | 55.38% | 49.10% | 19.60% |
| 1,000 | 989 | 0.172650 | 33.16% | 58.99% | 13.73% |
| 2,000 | 1,995 | 0.058794 | 19.15% | 68.71% | 8.65% |

The deployed handoff in `models/model.json` uses the 1,000-alert Validation
operating point (`threshold = 0.1726496531`). The selected cutoff is based on
Validation; the existing Test report is a final holdout and must not be used
to retune it.

## Remaining work

- The plan asks for two thresholds (block and review). The repository currently
  contains one operating cutoff per selected alert budget, not an approved
  block/review pair.
- No calibration curve, Brier score, reliability diagram, or calibrated
  probabilities are present in the committed aggregates. The row-level
  Validation scores are needed before calibration can be evaluated.
- Business owners must define which action is allowed at each risk tier and
  the operational alert capacity. Do not label the high-score tier as
  automatic blocking without that approval.
