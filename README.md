# Real-Time Payment Fraud Detection for an E-Commerce Platform

Group project for the Business Analytics course. The project develops a classification model that flags potentially fraudulent payment transactions, deploys it as a real-time scoring service with an analyst review interface, and monitors its behaviour after deployment. The project requirements are described in the [course guideline](docs/guideline/Ecommerce_Fraud_Detection_Project_Announcement.pdf).

## Analysis and report

- [Business question and capacity](docs/business_understanding.md) and [review policy](docs/report/business_recommendations.md)
- [Generation and cleaning](docs/report/data_generation_and_cleaning.md), [dictionary](docs/data_dictionary.md) and [account overlap](docs/synthetic_data_methodology.md)
- [EDA findings](docs/report/exploratory_data_analysis.md), [selected features](docs/feature_spec_da.md) and [model comparison](docs/report/features_and_model.md)
- [Cost scenarios and confusion counts](reports/evaluation/cost_analysis.md), [deployment and monitoring](docs/report/deployment_and_monitoring.md) and [limitations](docs/report/limitations_and_future_work.md)

Rebuild the cost report from committed aggregates with `python -m scripts.cost_analysis`. No transaction file or refit is required.

## Model Handoff

The handoff contains a fitted CatBoost pipeline for `TRANSFER` and `CASH_OUT` transactions. The proposed cutoff was selected on validation with a budget of up to 1,000 alerts and reused for both test and stream.

| Period | Alerts | Frauds detected | Precision | Recall | Fraud amount missed |
|---|---:|---:|---:|---:|---:|
| Test, steps 336–399 | 824 | 431 / 712 | 52.3% | 60.5% | 9.9% |
| Stream, steps 400–743 | 3,321 | 2,243 / 3,752 | 67.5% | 59.8% | 13.9% |

- **Evaluation** — review the proposed cutoff and feature set in the [model metadata](models/model.json). The [modeling workflow](docs/modeling_workflow.md) documents how to run the comparisons and call the shared training function.
- **Scoring** — load [`model.joblib`](models/model.joblib) with `joblib.load`. Build features from the chronological transaction history, pass the engineered columns listed in [`model.json`](models/model.json), and flag in-scope scores at or above its cutoff. See the [CatBoost handoff](docs/modeling_workflow.md#catboost-handoff) for the scoring contract.
- **Verification** — install the dependencies from the setup section and run `python -m unittest discover -s tests -v` from the repository root.

The fitted model uses six context fields generated conditionally on simulated fraud labels. The [model report](docs/report/features_and_model.md) includes comparisons that use only fields derived from the source transactions.

## Evaluation Dashboard

The evaluation dashboard provides an interactive overview of model performance, feature engineering impact, and rule-based baseline comparisons.

### Evaluation Components

- **Model Comparison** — compares CatBoost, LightGBM, XGBoost, TabM and TabICL using Average Precision, Precision, Recall and Missed Fraud Amount Share.
- **Feature Engineering Impact** — evaluates the performance improvement from Base to Full feature sets across the selected models.
- **Rule-Based Baselines** — compares simple fraud detection rules against the validation dataset.
- **Operational Trade-off** — presents the relationship between alert volume and fraud detection performance.

### Run the Evaluation Dashboard

Run the dashboard from the repository root:

```bash
streamlit run scripts/evaluation_dashboard.py
```

The dashboard reads the following evaluation results:

- `reports/evaluation/model_comparison.csv`
- `reports/evaluation/rule_baselines_validation.csv`

A static evaluation report is available at:

`reports/evaluation/Fraud Detection Evaluation.pdf`

**Note:** The dashboard presents validation results. These results should not be interpreted as final production performance.

## Deployment and Monitoring

The model is served by a FastAPI service that computes recipient-history features online, and a Streamlit dashboard provides the analyst review queue, live scoring and monitoring pages. Both services are deployed on Render using [`render.yaml`](render.yaml). The [deployment and monitoring report](docs/report/deployment_and_monitoring.md) describes the results and the [deployment runbook](docs/deployment.md) lists every command.

- **Live API**: <https://fraud-scoring-api-r3kg.onrender.com> (interactive docs: [/docs](https://fraud-scoring-api-r3kg.onrender.com/docs))
- **Live review queue**: <https://fraud-review-dashboard.onrender.com>

| Check | Result |
|---|---|
| Golden set (live Render API vs offline scores) | Max difference `8.7e-19` on 1,000 engineered rows and `1.7e-18` on 30,910 raw rows (0 mismatches) |
| Live cloud latency (Render free tier) | 9.3 ms server median (205 ms HTTP round-trip) per single payment; 456 ms per batch of 2,000 (0.25 ms/tx) |
| Full stream replay through the API, steps 400–743 | 3,321 alerts and 2,243 frauds detected, identical to the handoff |
| Retraining triggers on the drift scenario | Data drift at step 568 (label-free), concept drift at step 688 (rolling recall 38%) |

```bash
python -m scripts.build_serving_artifacts --data data/interim/full_data.parquet.gzip
uvicorn app.api.main:app --port 8000
python -m scripts.check_golden_set
python -m scripts.make_drift_stream
python -m scripts.replay_stream --stream data/stream/stream_drift.parquet --reset
python -m scripts.run_monitoring --logs data/stream/replay_natural.parquet data/stream/replay_drift.parquet data/stream/replay_control.parquet
streamlit run app/dashboard/app.py
```
## Repository structure

```
intro2ba/
├── app/
│   ├── api/                                            # FastAPI scoring service with online history features
│   └── dashboard/                                      # Streamlit review queue for fraud analysts
├── data/                                               # not versioned
│   ├── interim/                                        # synthetic fields, merged data and cleaned data
│   ├── processed/                                      # training, validation and test sets
│   ├── raw/                                            # original Kaggle data and its parquet conversion
│   └── stream/                                         # stream period used for replay, including drift scenarios
├── docs/
│   ├── guideline/
│   │   └── Ecommerce_Fraud_Detection_Project_Announcement.pdf   # course guideline
│   ├── report/                                         # report sections prepared by each member
│   ├── data_dictionary.md                              # description of the original and synthetic columns
│   ├── deployment.md                                   # runbook for the API, dashboard, replay and monitoring
│   └── feature_spec_da.md                              # features proposed from the exploratory analysis
├── models/                                             # trained model, decision thresholds and baseline metrics
├── notebooks/
│   ├── cleaning/                                       # data cleaning with before and after comparisons
│   │   └── download_and_clean_data.ipynb               # download of the Kaggle data and cleaning
│   ├── data_generation/                                # development and checks of the data generator
│   │   └── generate_fake_data.ipynb                    # generation of the synthetic contextual fields
│   ├── eda/
│   │   ├── eda_kaggle.ipynb                            # exploratory analysis of the original Kaggle data (read first)
│   │   └── eda_merged.ipynb                            # exploratory analysis of the data after synthetic generation
│   ├── features/                                       # feature construction and selection
│   ├── modeling_evaluation/                            # training, class imbalance handling, threshold selection, evaluation
│   └── monitoring/                                     # drift and performance analysis
├── reports/
│   ├── figures/
│   │   └── eda/
│   │       ├── kaggle/                                 # figures from the analysis of the original Kaggle data
│   │       │   ├── amount_distribution.png             # amount distribution of fraudulent and legitimate transactions
│   │       │   ├── balance_patterns.png                # balance patterns before and after the transaction
│   │       │   ├── feature_auc.png                     # single-feature AUC of candidate and excluded features
│   │       │   ├── feature_correlation.png             # Spearman correlation between candidate features
│   │       │   ├── fraud_rate_by_amount_and_type.png   # fraud rate by amount decile for TRANSFER and CASH_OUT
│   │       │   ├── fraud_rate_by_recipient_history.png # fraud rate by number of earlier transactions to the recipient
│   │       │   ├── fraud_value_concentration.png       # cumulative share of fraud value by case
│   │       │   ├── split_cumulative_share.png          # cumulative transactions and frauds by step, with split points
│   │       │   ├── type_volume_fraud_rate.png          # volume and fraud rate by transaction type
│   │       │   ├── volume_fraud_by_day.png             # legitimate volume, frauds and fraud rate by day
│   │       │   └── volume_fraud_by_hour.png            # legitimate volume, frauds and fraud rate by hour of day
│   │       └── merged/                                 # figures from the analysis of the data after synthetic generation
│   │           ├── account_age_by_label.png            # sender and recipient account age by class
│   │           ├── context_fields_fraud_rate.png       # fraud rate by distance, address mismatch and failed attempts
│   │           ├── diagnostic_models.png               # ROC-AUC and AUC-PR of diagnostic models by feature group
│   │           ├── feature_auc.png                     # single-feature AUC of Kaggle-derived and synthetic features
│   │           ├── feature_correlation.png             # Spearman correlation between Kaggle-derived and synthetic features
│   │           ├── geographic_patterns.png             # distance distribution and fraud rate by distance and address mismatch
│   │           ├── psi_by_period.png                   # PSI of each feature by period of the proposed split
│   │           ├── recipient_velocity.png              # fraud rate by recipient velocity and recency
│   │           └── user_agent_by_label.png             # user-agent shares and fraud rate
│   ├── final/                                          # final report (PDF) and presentation slides (PPTX)
│   └── monitoring/                                     # daily and phase metrics, trigger log, PSI figures, Evidently reports
├── deploy/                                             # dashboard Dockerfile
├── scripts/                                            # serving artifacts, drift streams, replay, golden-set check, monitoring
├── src/
│   └── fraud/
│       ├── data/                                       # data generation, cleaning and splitting
│       ├── evaluation/                                 # metrics, cost functions and threshold selection
│       ├── features/                                   # feature functions based on past transactions only
│       ├── models/                                     # shared training function
│       └── monitoring/                                 # drift detection and retraining triggers
├── tests/                                              # API consistency test on a reference set and unit tests
│   └── golden/                                         # golden set of engineered rows and raw stream transactions
├── .dockerignore                                       # files excluded from the Docker build context
├── .gitignore                                          # files excluded from version control
├── Dockerfile                                          # scoring API image (Hugging Face Spaces, Render)
├── README.md                                           # project overview and repository structure
├── render.yaml                                         # Render blueprint for the API and dashboard
└── requirements.txt                                    # Python dependencies
```

Empty directories contain a `.gitkeep` file so that they are kept in version control.

## Conventions

- Notebooks are used for exploration and documentation. Code shared between components or used by the API is placed in `src/fraud/`.
- Files are named by content, for example `eda_kaggle.ipynb`, `eda_merged.ipynb` and `generator.py`.
- The `data/` directory is not versioned because the files exceed the GitHub size limit. Each member places the Kaggle data in `data/raw/`.
- Code, documentation and notebooks are written in English.

## Setup

Install the dependencies:

```bash
pip install -r requirements.txt
```

Download the [Online Payments Fraud Detection Dataset](https://www.kaggle.com/datasets/rupakroy/online-payments-fraud-detection-dataset) and place `kaggle dataset.zip`, or the extracted `PS_20174392719_1491204439457_log.csv`, in `data/raw/`.

Alternatively, you can skip the synthetic data generation step and download the [synthesized dataset here.](https://drive.google.com/file/d/1p4JeMKKXDRkuhWAEYI8U0cZw7iMURaL-/view?usp=sharing)

For the published experiment, place the frozen enriched file at `data/interim/full_data.parquet.gzip`. Verify the [snapshot hash](docs/synthetic_data_methodology.md). Run [cleaning](notebooks/cleaning/download_and_clean_data.ipynb) with the original source to audit it. The default run preserves existing data. Run Kaggle EDA before merged EDA to create the raw parquet reference.

For a new simulation only, enable the cleaning notebook's raw export, then run [generation](notebooks/data_generation/generate_fake_data.ipynb) from its directory. Its output is `data/processed/full_data.parquet.gzip`. Cleaning and merged EDA prefer the frozen interim file when both exist. Pass the intended path explicitly to training scripts. Keep new results separate from the published snapshot.

Notebooks can be executed from the command line:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/eda/eda_kaggle.ipynb
```
