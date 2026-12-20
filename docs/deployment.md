# Deployment and Monitoring Runbook

This runbook covers Modules 6 and 7: the scoring API, the analyst review queue, stream replay, golden-set checks and monitoring. Run every command from the repository root with the full dataset at `data/interim/full_data.parquet.gzip`.

## Components

| Component | Code | Output |
|---|---|---|
| Online recipient history | `src/fraud/features/online.py` | Same history features as `build_features`, one transaction at a time |
| Scoring API (FastAPI) | `app/api/main.py`, `app/api/schemas.py`, `app/api/service.py` | `/predict`, `/predict/features`, `/health`, `/model`, `/metrics`, `/admin/reset` |
| Review queue (Streamlit) | `app/dashboard/app.py`, `app/dashboard/ui/` | Review queue, live scoring, monitoring and service pages |
| Serving artifacts | `scripts/build_serving_artifacts.py` | `models/serving.json`, `models/recipient_history.npz`, reference samples, golden sets |
| Drift stream | `src/fraud/data/generator.py`, `scripts/make_drift_stream.py` | `data/stream/stream_{natural,drift,control}.parquet`, `drift_params.json` |
| Golden-set check | `scripts/check_golden_set.py` | `reports/monitoring/golden_set_check.json` |
| Stream replay | `scripts/replay_stream.py` | `data/stream/replay_<scenario>.parquet` |
| Monitoring and triggers | `src/fraud/monitoring/`, `scripts/run_monitoring.py` | `reports/monitoring/` CSV, JSON, PNG and Evidently HTML |

## 1. Install

```bash
pip install -r requirements.txt
```

Use Python 3.12. On Windows, keep the virtual environment on a short path such as `C:\venvs\intro2ba`: scikit-learn fails to load its DLLs when the full path exceeds 260 characters.

## 2. Build serving artifacts

```bash
python -m scripts.build_serving_artifacts --data data/interim/full_data.parquet.gzip
```

The script rebuilds features over the full timeline, scores validation, test and stream with `models/model.joblib`, and stops if any alert or fraud count differs from `models/model.json`. It then writes:

- `models/recipient_history.npz`: receipt counts, last receipt step and receipts from steps 376–399 for 2,454,411 recipients (11.7 MB).
- `models/serving.json`: scope, input columns, the review threshold from `model.json` (0.1726, the 1,000-alert validation budget), the priority threshold (0.3877, the 500-alert budget), the data checksum and the replayed metrics.
- `models/reference_train.parquet` and `models/reference_validation.parquet`: 100,000-row samples used as drift references.
- `tests/golden/golden_features.parquet`: 1,000 engineered test rows (250 frauds) with offline scores.
- `tests/golden/golden_stream.parquet`: all 30,910 transactions of step 400 with offline history features and scores.

## 3. Run the API and the dashboard locally

```bash
uvicorn app.api.main:app --port 8000
streamlit run app/dashboard/app.py
```

Interactive API documentation is at <http://localhost:8000/docs>. Set `ADMIN_TOKEN` before starting the API to protect `/admin/reset`; when it is unset the endpoint is open and the API logs a warning.

### Scoring contract

`POST /predict` accepts up to 20,000 transactions in arrival order:

```json
{
  "transactions": [{
    "transaction_id": "T6362000", "step": 400, "type": "TRANSFER", "amount": 181000.0,
    "nameOrig": "C1305486145", "nameDest": "C553264065", "user_agent": "Linux",
    "orig_account_age": 3, "dest_account_age": 12, "address_mismatch": 1,
    "failed_attempts": 1, "distance_to_billing": 5400
  }],
  "update_history": true,
  "explain": true,
  "return_features": false
}
```

- Send every transaction type. All types update recipient history; only `TRANSFER` and `CASH_OUT` are scored, the rest return `decision = "not_scored"`.
- Steps must not decrease. A batch older than the current history returns `409`. Use `update_history: false` for what-if scoring that leaves history unchanged.
- `decision` is `priority_review` at a score of at least 0.3877, `review` at 0.1726 and `approve` below. Both tiers send the transaction to an analyst. Automatic blocking needs business approval (see `docs/evaluation/THRESHOLD_ANALYSIS.md`).
- With `explain: true`, flagged transactions return up to three risk factors from CatBoost SHAP values.
- History lives in memory. A restart or `POST /admin/reset` returns it to the step-399 snapshot.

## 4. Golden-set check

Run this before every replay and after every deployment. It exits with status 1 on failure.

```bash
python -m scripts.check_golden_set --api-url http://localhost:8000
```

The check compares (1) 1,000 engineered rows through `/predict/features` and (2) the 30,910 raw transactions of step 400 through `/predict`, after a history reset, with the offline pipeline. It passes when every score is within 1e-6, every alert decision matches and the recipient history features are identical.

## 5. Create the drift stream and replay it

```bash
python -m scripts.make_drift_stream --data data/interim/full_data.parquet.gzip
python -m scripts.replay_stream --stream data/stream/stream_drift.parquet --api-url http://localhost:8000 --reset
```

`make_drift_stream` writes three scenarios over steps 400–743:

| Phase | Steps | `natural` | `drift` | `control` |
|---|---|---|---|---|
| normal | 400–519 | original rows | original rows | original rows |
| data_drift | 520–639 | original rows | legitimate customers change (`DATA_DRIFT`) | regenerated with baseline parameters |
| concept_drift | 640–743 | original rows | fraudsters copy legitimate context (`CONCEPT_DRIFT`) | regenerated with baseline parameters |

The presets and seeds are in `src/fraud/data/generator.py` and are saved to `data/stream/drift_params.json`. The replay client sends batches of 2,000 transactions without labels, then joins the labels to the responses in its log. Use `--sleep` to slow a live demo, `--in-process` to run without a server and `--start-step`/`--end-step` to replay a slice.

## 6. Monitoring and retraining triggers

```bash
python -m scripts.run_monitoring --logs data/stream/replay_natural.parquet data/stream/replay_drift.parquet data/stream/replay_control.parquet
```

The script computes daily (24-step) and rolling three-day metrics, PSI against the training sample for every model input and PSI of the score against validation. It evaluates the triggers in `src/fraud/monitoring/triggers.py`, writes Evidently reports for each phase of the drift scenario and exports the drift scenario's alerts to `app/dashboard/sample/review_queue.parquet` for the deployed dashboard.

## 7. Deploy

Both services are deployed publicly on the Render free tier via `render.yaml`:

- **Live API**: <https://fraud-scoring-api-r3kg.onrender.com> (`/docs`, `/health`)
- **Live review queue**: <https://fraud-review-dashboard.onrender.com>

### Render (deployed)

`render.yaml` defines both services on the free plan. In Render, choose **New > Blueprint**, select the GitHub repository and set `API_URL` and `ADMIN_TOKEN` on `fraud-review-dashboard` to match `fraud-scoring-api`. The API uses about 270 MB of memory after loading the model and history and about 333 MB after replaying the full stream, within the 512 MB free limit. Free Render services sleep after 15 minutes without traffic, so the first request after idle can take close to a minute; the replay client retries for that reason.

Verify the deployed API with the golden-set check and latency benchmark:

```bash
python -m scripts.check_golden_set --api-url https://fraud-scoring-api-r3kg.onrender.com --admin-token <token> --benchmark
```

### Hugging Face Spaces (optional Docker bundle)

`scripts/prepare_hf_space.py` packages standalone Docker Space folders (note: Hugging Face requires a PRO subscription to host Docker Spaces on `cpu-basic`):

```bash
python -m scripts.prepare_hf_space
hf auth login
hf upload <user>/fraud-scoring-api build/hf-api . --repo-type=space
hf upload <user>/fraud-review-dashboard build/hf-dashboard . --repo-type=space
```

### Streamlit Community Cloud (dashboard only)

Point a new app at `app/dashboard/app.py` on `main`. Streamlit reads `app/dashboard/requirements.txt`. Add `API_URL` and `ADMIN_TOKEN` under **Secrets**.

## Tests

```bash
python -m unittest discover -s tests -v
```

`tests/test_online_features.py` checks online history against `build_features` on random timelines. `tests/test_api.py` runs the golden sets through the FastAPI app and checks the request contract. `tests/test_monitoring.py` covers PSI, the generator presets and the trigger rules.
