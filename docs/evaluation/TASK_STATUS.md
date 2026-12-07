# Evaluation task status — Dương

Status below is based only on files and artifacts visible on the repository
branches reviewed on 2026-12-08. “Partial” means evidence exists but the
deliverable in the plan is not fully satisfied.

| Plan task | Status | Evidence / remaining gap |
|---|---|---|
| Ma trận chi phí | Partial | `metrics.py` exposes FP review cost and FN loss fraction. No team-approved values for either assumption; no defensible total monetary cost yet. |
| `metrics.py` | Implemented baseline | Precision, Recall, F1, specificity, alert rate, missed-fraud amount/share, AP and ROC-AUC are available. Cost is only computed with explicit assumptions. |
| Baseline bằng luật | Not run | `isFlaggedFraud` is documented as a naive baseline (16 flags in full data), but no validation metrics are committed. The follow-up runner in this patch computes it plus a transparent amount heuristic; run it against the local full timeline. |
| Lưới mất cân bằng (nháp) | Partial | Shared trainer supports none/weight/undersample/SMOTE. Existing retune report compares all four for LightGBM Full, not a complete grid across all models and feature sets. |
| So sánh model | Implemented on Validation | Five model families have Base/Full benchmark artifacts. Consolidated table is in `reports/evaluation/model_comparison.csv`. |
| Chốt config | Implemented handoff | CatBoost Full config and input columns are recorded in `models/model.json`; the model artifact is present on the modeling/evaluation branch. |
| Threshold + calibrate | Partial | Validation alert-budget thresholds exist at 500/1,000/2,000. No approved two-threshold block/review policy or probability calibration evidence. |
| Đánh giá trên test | Existing result; do not rerun | CatBoost Full Test metrics are in `models/model.json` and `reports/tabular_holdout_catboost.json`. Preserve the one-time holdout principle. |
| Phân tích lỗi | Partial | Validation missed fraud counts by TRANSFER/CASH_OUT and aggregate missed amount are available. No amount-by-type breakdown or row-level missed cases in committed aggregates. |
| Gói bàn giao MLOps | Partial | `models/model.json`, `models/model.joblib`, evaluation metrics and workflow docs exist. Golden set and approved drift/performance trigger thresholds are not evidenced. |
| Viết phần report | Partial / draft | Existing evaluation report plus comparison, error-analysis and threshold notes. Needs team approval for cost assumptions, KPI and risk policy. |

## Branch coverage

- `feature/eda` and `feature/synthetic-data` are behind `main` and have no
  commits unique to those branches in the current comparison; their work is
  already represented in `main`.
- `feature/modeling-handoff` is one commit ahead of `main` and contains the
  modeling implementation and model artifacts.
- `feature/evaluation` is five commits ahead of `main` and contains the
  modeling handoff plus the Evaluation package and reports.

The large transaction datasets are not versioned in Git, so data-dependent
baseline execution and row-level error analysis require the local dataset.
