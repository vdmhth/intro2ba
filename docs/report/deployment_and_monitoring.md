# Deployment, Monitoring and Retraining Triggers

## Scoring Service

The CatBoost handoff model is served by a FastAPI application. Two of its inputs, the recipient's earlier receipts and its receipts in the last 24 steps, depend on transaction history. Offline, `build_features` computes them over the full timeline. The service computes them one transaction at a time from an in-memory history that starts from a snapshot of every receipt up to step 399: 2,454,411 recipients, their receipt counts and last receipt step, and the receipts of the last 24 steps (11.7 MB on disk). Each transaction is scored with the history before it and then added to it, which reproduces the offline rule that ties within a step follow arrival order. All transaction types update history, and only `TRANSFER` and `CASH_OUT` are scored.

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Score up to 20,000 transactions in arrival order, optionally with risk factors and model inputs |
| `POST /predict/features` | Score engineered features directly, used for the golden-set model check |
| `GET /health`, `/model`, `/metrics` | Service state, thresholds and offline metrics, running alert counts and latency |
| `POST /admin/reset` | Return history to the snapshot before a replay or a golden-set check (token protected) |

Each scored transaction receives one of three decisions. `priority_review` uses the validation cutoff at the 500-alert budget (score ≥ 0.388), `review` the deployed cutoff at the 1,000-alert budget (score ≥ 0.173), and `approve` applies below. On the natural stream, 75.0% of priority alerts and 43.5% of review alerts were fraud. For flagged transactions, the API returns up to three risk factors from CatBoost SHAP values, such as the hour, amount or a new recipient, so analysts can see why a payment entered the queue.

Requests are validated with Pydantic. A batch that is older than the current history is rejected with status 409, because accepting it would change the features of transactions already scored. What-if requests (`update_history: false`) compute features without recording the transaction.

## Consistency with the Offline Pipeline

| Check | Rows | Result |
|---|---:|---|
| Model parity: engineered test rows through `/predict/features` | 1,000 (250 frauds) | Maximum score difference 0.0 |
| End-to-end parity: raw transactions of step 400 through `/predict` | 30,910 sent, 14,393 scored | Maximum score difference 0.0; identical history features and decisions |
| Full replay of the stream (steps 400–743) | 606,500 sent, 255,266 scored | 3,321 alerts and 2,243 of 3,752 frauds detected, identical to `models/model.json` |

The golden-set check runs before every replay and after every deployment, and the replay starts only if it passes. The same check passed against an API started from the deployment bundle alone. The serving artifacts script also replays validation, test and stream offline and stops if any count differs from the model metadata, which confirms that the dataset matches the one used for model selection.

## Performance

On a local laptop, one transaction takes 4.5 ms in the service (median) and 5.9 ms including HTTP. Batches of 2,000 transactions take 61 ms in the service, about 0.04 ms per transaction, and the replay client sustains about 11,000 transactions per second. The service uses about 270 MB of memory after loading and 333 MB after the full stream, within the 512 MB of the Render free plan.

On the live Render free-tier deployment (`https://fraud-scoring-api-r3kg.onrender.com`), the golden-set check passes with maximum score difference `8.7e-19` on 1,000 engineered rows and `1.7e-18` on 30,910 raw step-400 transactions (0 decision or history-feature mismatches). Across 15 warm single-transaction requests (with SHAP explanations), median server latency is 9.3 ms (p95 11.7 ms) and median HTTP round-trip is 205 ms (p95 231 ms). Batches of 2,000 transactions take 456 ms median on the server (0.25 ms per transaction; 1.60 s HTTP round-trip).

## Deployment

Both services are deployed publicly on the Render free tier via the repository's Blueprint (`render.yaml`) and Docker build files (`Dockerfile` and `deploy/dashboard.Dockerfile`). The dashboard connects to the scoring API via `API_URL` and authenticates history resets via `ADMIN_TOKEN`. Free Render instances spin down after 15 minutes of inactivity, so the first request after an idle period incurs a cold start of roughly 40–60 seconds; the replay client retries automatically.

- **Live API**: <https://fraud-scoring-api-r3kg.onrender.com> (interactive docs at `/docs`)
- **Live review queue**: <https://fraud-review-dashboard.onrender.com>

The Streamlit dashboard has four pages. The **review queue** lists alerts by tier and score, shows the score, risk factors and model inputs of a selected alert, and records the analyst's outcome (confirmed fraud, legitimate or escalate) with a note. **Live scoring** replays the first stream hour through the API in batches and offers what-if scoring of a single transaction. **Monitoring** shows rolling performance, alert volume, PSI by feature, the trigger log and the Evidently reports. **Service status** shows the model version, history state and offline metrics.

## Stream with Drift

The stream period is split into three phases of about five days, and three versions of the stream are replayed. The drift scenario changes the generator parameters of `src/fraud/data/generator.py`, a seeded version of the Data Engineer's notebook.

| Phase | Steps | Scored | Frauds | Drift scenario |
|---|---|---:|---:|---|
| Normal | 400–519 | 137,272 | 1,308 | Original rows |
| Data drift | 520–639 | 81,606 | 1,286 | Legitimate customers change: more mobile devices, younger accounts, more cross-border addresses, more failed attempts and 25% higher amounts |
| Concept drift | 640–743 | 36,388 | 1,158 | Fraudulent transactions take the context distributions of legitimate ones, as with account takeover and local proxies |

The **natural** scenario replays the stream unchanged. The **control** scenario regenerates the fields of phases two and three with the baseline parameters. It checks that regeneration alone does not create drift.

## Monitoring Results

Performance is measured on daily (24-step) windows and on a rolling three-day window. Labels are joined after scoring, as delayed chargebacks or analyst outcomes would be. Data drift is the population stability index (PSI) of each model input on each day, compared with a 100,000-row sample of the training period. Prediction drift is the PSI of the score distribution compared with validation. Evidently reports compare each phase with validation for both data drift and classification quality.

| Phase | Scenario | Alerts | Precision | Recall | Missed fraud amount | Average precision |
|---|---|---:|---:|---:|---:|---:|
| Normal | All | 1,342 | 60.7% | 62.3% | 12.7% | 0.643 |
| Data drift | Natural | 1,151 | 65.9% | 58.9% | 17.7% | 0.653 |
| Data drift | Drift | 1,528 | 49.5% | 58.8% | 14.5% | 0.536 |
| Concept drift | Natural | 828 | 80.9% | 57.9% | 12.1% | 0.768 |
| Concept drift | Drift | 601 | 72.1% | 37.4% | 30.2% | 0.554 |

Data drift left recall almost unchanged but increased alerts by 33% and lowered precision from 65.9% to 49.5%, because the new legitimate customers resemble earlier fraud on account age and device. The PSI of account ages rose to 0.44–0.46 and of the user agent to 0.26, and the score PSI rose from below 0.09 to 0.49–0.53. Concept drift barely changed the input distributions, since frauds are about 3% of scored rows, but recall fell from 57.9% to 37.4% and the missed fraud amount more than doubled. Only label-based monitoring can detect this change.

On the natural stream, the hour features (daily PSI 0.35–2.6) and receipts in the last 24 hours (daily PSI 1.4–4.7) differ from training every day, while rolling recall stays between 57% and 65%. The hour mix follows the PaySim daily volume curve, and receipts per recipient fall with platform volume, which is about ten times lower after step 400. These features are reported on the dashboard but excluded from the data drift trigger. Without the exclusion, every day of the natural stream would raise a drift alert.

## Retraining Triggers

The thresholds are anchored to the Evaluation KPI proposal: recall of at least 58%, precision of at least 30%, a missed fraud amount of at most 15% and about 440 alerts per day (1,000 per validation period). They are a proposal for team approval.

| Trigger | Rule | Action |
|---|---|---|
| Performance retrain | Rolling recall below 50% or missed fraud amount above 25%, for two consecutive days, with at least 30 labelled frauds | Retrain |
| Data drift retrain (label-free) | At least two monitored features with PSI ≥ 0.25 on three consecutive days | Retrain on recent data |
| Threshold review | Rolling precision below 20% | Review the cutoff with Evaluation |
| Warnings | Recall below 58%, missed amount above 15%, precision below 30%, any monitored feature or the score with PSI ≥ 0.25, more than 660 alerts per day | Investigate |

Windows with fewer than 500 scored rows are not evaluated for drift, because PSI on small samples is unstable. The last stream day has 94 scored rows.

| Scenario | Days OK / warning / retrain | First retrain trigger |
|---|---|---|
| Natural | 9 / 6 / 0 | None |
| Control | 10 / 5 / 0 | None |
| Drift | 5 / 4 / 6 | Step 568, third day of data drift (label-free); then step 688, third day of concept drift (recall 38%) |

The natural and control streams never trigger retraining. Their warnings come from recall and missed amount near the KPI floor. In the drift scenario, the score PSI and the account-age PSI raise warnings on the first day of data drift, and the retraining trigger follows on the third day. Concept drift raises a recall warning on its first day and a retraining trigger on its third day, while every monitored feature remains below PSI 0.25.

## Risk-Policy Implications

- Route both tiers to manual review. The priority tier is 75% fraud on the natural stream, but blocking it automatically would stop one legitimate payment for every three frauds and needs business approval.
- Monitor precision and alert volume as well as recall. Data drift increased review volume and lowered precision without affecting recall.
- Treat labels as a required input. Concept drift was invisible to every input-distribution check, so chargebacks and analyst outcomes must reach monitoring within a few days.

## Limitations

- History lives in memory, so a restart returns it to the step-399 snapshot. A production service would keep it in a shared store such as Redis and run several workers against it.
- The drift scenarios are simulated with the same generator that created the context fields, so detection is easier than for real drift.
- Labels are assumed to arrive within the evaluation window. Real chargebacks can take weeks, which delays the performance trigger by the same amount.
- Retraining itself is not automated. A trigger produces a recommendation and the reasons behind it.

[Monitoring summary](../../reports/monitoring/monitoring_summary.json) · [Trigger configuration](../../reports/monitoring/trigger_config.json) · [Golden-set check](../../reports/monitoring/golden_set_check.json) · [Runbook](../deployment.md)
