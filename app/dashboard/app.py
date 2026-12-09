"""Fraud-analyst review queue and monitoring dashboard.

Run from the repository root:
    streamlit run app/dashboard/app.py

Settings (environment variables or Streamlit secrets):
    API_URL      scoring API, default http://localhost:8000
    ADMIN_TOKEN  needed only for "Reset API history" when the API sets one
    QUEUE_FILE   replay log to review, default data/stream/replay_drift.parquet,
                 falling back to the committed sample app/dashboard/sample/review_queue.parquet
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_QUEUE = ROOT / "app" / "dashboard" / "sample" / "review_queue.parquet"
MONITORING_DIR = ROOT / "reports" / "monitoring"
GOLDEN_STREAM = ROOT / "tests" / "golden" / "golden_stream.parquet"
DECISIONS_FILE = Path(os.environ.get("DECISIONS_FILE", ROOT / "data" / "stream" / "analyst_decisions.csv"))
ALERTS = ("review", "priority_review")
TIER_LABELS = {"priority_review": "Priority review", "review": "Review", "approve": "Approve",
               "not_scored": "Not scored"}
SEND_COLUMNS = ["transaction_id", "step", "type", "amount", "nameOrig", "nameDest", "user_agent",
                "orig_account_age", "dest_account_age", "address_mismatch", "failed_attempts",
                "distance_to_billing"]


def setting(name: str, default: str | None = None) -> str | None:
    if name in os.environ:
        return os.environ[name]
    try:
        return st.secrets[name]
    except Exception:  # no secrets file
        return default


API_URL = (setting("API_URL", "http://localhost:8000") or "").rstrip("/")
ADMIN_TOKEN = setting("ADMIN_TOKEN")

st.set_page_config(page_title="Fraud Review Queue", page_icon="🛡️", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; max-width: 1500px;}
      [data-testid="stMetric"] {background: #f7f9fc; border: 1px solid #e5eaf1; border-radius: 10px;
                                padding: 10px 14px;}
      .reason {padding: 6px 10px; margin: 4px 0; border-left: 4px solid #c62828; background: #fff5f5;
               border-radius: 4px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------- API helpers
def api(method: str, path: str, **kwargs):
    try:
        response = requests.request(method, API_URL + path, timeout=60, **kwargs)
        response.raise_for_status()
        return response.json(), None
    except requests.RequestException as error:
        detail = getattr(getattr(error, "response", None), "text", "") or str(error)
        return None, detail[:500]


@st.cache_data(ttl=3, show_spinner=False)
def api_health():
    return api("GET", "/health")


@st.cache_data(ttl=300, show_spinner=False)
def api_model():
    return api("GET", "/model")


# ------------------------------------------------------------------- data loading
@st.cache_data(show_spinner="Loading review queue…")
def load_queue(path: str) -> pd.DataFrame:
    columns = None
    frame = pd.read_parquet(path, columns=columns)
    frame = frame[frame["in_scope"]].copy()
    frame["hour"] = frame["step"] % 24
    frame["day"] = (frame["step"] - 400) // 24 + 1
    frame["tier"] = frame["decision"].map(TIER_LABELS)
    return frame


def queue_source() -> Path | None:
    configured = setting("QUEUE_FILE")
    for candidate in (configured, ROOT / "data" / "stream" / "replay_drift.parquet", SAMPLE_QUEUE):
        if candidate and Path(candidate).exists():
            return Path(candidate)
    return None


def load_decisions() -> pd.DataFrame:
    if DECISIONS_FILE.exists():
        return pd.read_csv(DECISIONS_FILE, dtype={"transaction_id": str})
    return pd.DataFrame(columns=["transaction_id", "outcome", "note", "analyst", "reviewed_at"])


def save_decision(transaction_id: str, outcome: str, note: str, analyst: str):
    decisions = load_decisions()
    decisions = decisions[decisions["transaction_id"] != transaction_id]
    row = pd.DataFrame([{
        "transaction_id": transaction_id, "outcome": outcome, "note": note, "analyst": analyst,
        "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }])
    DECISIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([decisions, row], ignore_index=True).to_csv(DECISIONS_FILE, index=False)


def parse_reasons(value) -> list[dict]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, str):
        return json.loads(value)
    return list(value)


def render_reasons(reasons: list[dict]):
    if not reasons:
        st.caption("No risk factor pushed this score up.")
        return
    for item in reasons:
        value = item.get("value")
        shown = f"{value:,.0f}" if isinstance(value, (int, float)) and item["feature"] == "amount_log" else value
        st.markdown(
            f"<div class='reason'><b>{item['label']}</b>: {shown} "
            f"<span style='color:#888'>(+{item['contribution']:.2f} log-odds)</span></div>",
            unsafe_allow_html=True,
        )


def score_gauge(score: float, review: float, priority: float):
    figure = go.Figure(go.Indicator(
        mode="gauge+number", value=score * 100, number={"suffix": "%", "valueformat": ".1f"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#37474f"},
               "steps": [{"range": [0, review * 100], "color": "#e8f5e9"},
                         {"range": [review * 100, priority * 100], "color": "#fff3e0"},
                         {"range": [priority * 100, 100], "color": "#ffebee"}]},
        title={"text": "Fraud score"},
    ))
    figure.update_layout(height=220, margin=dict(l=10, r=10, t=40, b=0))
    return figure


# ------------------------------------------------------------------- sidebar
health, health_error = api_health()
model, _ = api_model()
thresholds = (model or {}).get("thresholds", {"review": 0.1726, "priority_review": 0.3877})

with st.sidebar:
    st.title("🛡️ Fraud operations")
    page = st.radio("Page", ["Review queue", "Live scoring", "Monitoring", "Service status"])
    st.divider()
    if health:
        st.success(f"API online · {health['model_version']}")
        st.caption(f"History at step {health['history_step']} · {health['history_updates']:,} updates")
    else:
        st.error("API unreachable")
        st.caption(API_URL)
    st.caption(f"Review threshold {thresholds['review']:.3f} · priority {thresholds['priority_review']:.3f}")
    analyst = st.text_input("Analyst", value="analyst-1")
    show_truth = st.toggle("Show simulated ground truth", value=True,
                           help="The stream is simulated, so the true label is known. Hide it for a blind review.")


# ------------------------------------------------------------------- review queue
def page_review_queue():
    source = queue_source()
    st.header("Analyst review queue")
    if source is None:
        st.warning("No replay log found. Run scripts/replay_stream.py or add the sample queue file.")
        return
    queue = load_queue(str(source))
    decisions = load_decisions()
    st.caption(f"Source: `{source.relative_to(ROOT) if source.is_relative_to(ROOT) else source}` · "
               f"{len(queue):,} scored transactions")

    filters = st.columns([2, 2, 2, 1])
    phases = sorted(queue["phase"].dropna().unique()) if "phase" in queue else []
    chosen_phases = filters[0].multiselect("Phase", phases, default=phases)
    days = sorted(queue["day"].unique())
    day_range = filters[1].select_slider("Day", options=days, value=(days[0], days[-1]))
    tiers = filters[2].multiselect("Tier", ["Priority review", "Review"], default=["Priority review", "Review"])
    only_open = filters[3].toggle("Open only", value=True)

    alerts = queue[queue["decision"].isin(ALERTS) & queue["tier"].isin(tiers)
                   & queue["day"].between(*day_range)]
    if phases:
        alerts = alerts[alerts["phase"].isin(chosen_phases)]
    alerts = alerts.merge(decisions[["transaction_id", "outcome"]], on="transaction_id", how="left")
    reviewed = alerts["outcome"].notna()

    metrics = st.columns(5)
    metrics[0].metric("Alerts in view", f"{len(alerts):,}")
    metrics[1].metric("Priority", f"{(alerts['decision'] == 'priority_review').sum():,}")
    metrics[2].metric("Reviewed", f"{reviewed.sum():,}")
    confirmed = (alerts["outcome"] == "Confirmed fraud").sum()
    metrics[3].metric("Confirmed fraud", f"{confirmed:,}",
                      f"{confirmed / reviewed.sum():.0%} of reviewed" if reviewed.any() else None)
    if show_truth:
        metrics[4].metric("Precision (simulated truth)", f"{alerts['isFraud'].mean():.0%}" if len(alerts) else "–")

    view = alerts[~reviewed] if only_open else alerts
    view = view.sort_values(["decision", "score"], ascending=[True, False])
    table = view[["transaction_id", "day", "hour", "phase", "type", "amount", "tier", "score", "outcome"]
                 + (["isFraud"] if show_truth else [])].head(500)
    st.caption("Sorted by tier and score; showing the first 500. Select a row to review it.")
    selection = st.dataframe(
        table, hide_index=True, width="stretch", height=330, on_select="rerun",
        selection_mode="single-row",
        column_config={
            "score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.3f"),
            "amount": st.column_config.NumberColumn("Amount", format="%.2f"),
            "isFraud": st.column_config.CheckboxColumn("Fraud (truth)"),
        },
    )
    rows = selection.selection.rows if selection and selection.selection else []
    if not rows:
        st.info("Select an alert above to see its details and record a decision.")
        return
    item = table.iloc[rows[0]]
    record = queue[queue["transaction_id"] == item["transaction_id"]].iloc[0]

    st.divider()
    left, middle, right = st.columns([1.1, 1.3, 1.2])
    with left:
        st.subheader(f"{record['transaction_id']}")
        st.plotly_chart(score_gauge(float(record["score"]), thresholds["review"], thresholds["priority_review"]),
                        width="stretch")
        st.markdown(f"**{TIER_LABELS[record['decision']]}** · {record['type']} · "
                    f"**{record['amount']:,.2f}** · day {record['day']}, {record['hour']:02d}:00")
        st.caption(f"{record.get('nameOrig', '?')} → {record.get('nameDest', '?')} · phase {record.get('phase', '–')}")
        if show_truth:
            st.markdown("Ground truth: " + ("🔴 **fraud**" if record["isFraud"] else "🟢 legitimate"))
    with middle:
        st.subheader("Why it was flagged")
        render_reasons(parse_reasons(record.get("reasons")))
        feature_columns = [column for column in record.index if column.startswith("f_")]
        details = pd.DataFrame({"feature": [c[2:] for c in feature_columns],
                                "value": [record[c] for c in feature_columns]})
        with st.expander("Model inputs"):
            st.dataframe(details, hide_index=True, width="stretch")
    with right:
        st.subheader("Decision")
        with st.form(f"decision-{record['transaction_id']}"):
            outcome = st.radio("Outcome", ["Confirmed fraud", "Legitimate", "Escalate"], horizontal=True)
            note = st.text_area("Note", placeholder="e.g. customer confirmed by phone")
            if st.form_submit_button("Save decision", type="primary"):
                save_decision(record["transaction_id"], outcome, note, analyst)
                st.success("Saved")
                st.rerun()
        st.caption(f"Decisions are stored in `{DECISIONS_FILE.name}` and feed the label stream used by monitoring.")


# ------------------------------------------------------------------- live scoring
def page_live_scoring():
    st.header("Live scoring")
    tab_replay, tab_whatif = st.tabs(["Replay the next transactions", "Score a single transaction"])
    with tab_replay:
        st.write("Sends the first stream hour (step 400) to the API in arrival order. The API updates recipient "
                 "history after each transaction, exactly as in production. Reset the API history to start over.")
        if not GOLDEN_STREAM.exists():
            st.warning("tests/golden/golden_stream.parquet is missing.")
            return
        stream = pd.read_parquet(GOLDEN_STREAM)
        in_scope = stream["type"].isin(["TRANSFER", "CASH_OUT"]).to_numpy()
        # The API is the source of truth for how far the replay has gone, so the dashboard can never
        # resend rows or skip rows after a reset, a page reload or a second browser tab.
        current, error = api("GET", "/health")
        if error:
            st.error(f"API unreachable: {error}")
            return
        position = int(current["history_updates"])
        in_sync = current["history_step"] <= int(stream["step"].iloc[0]) and position <= len(stream)
        alerts = st.session_state.setdefault("live_alerts", {})
        cols = st.columns([1, 1, 1, 2])
        batch = cols[0].number_input("Batch size", 50, 5000, 500, step=50)
        if cols[1].button("Reset API history"):
            headers = {"X-Admin-Token": ADMIN_TOKEN} if ADMIN_TOKEN else {}
            _, error = api("POST", "/admin/reset", headers=headers)
            if error:
                st.error(error)
            else:
                st.session_state["live_alerts"] = {}
                st.session_state.pop("live_latency", None)
                api_health.clear()
                st.rerun()
        send = cols[2].button("Send next batch", type="primary", disabled=not in_sync or position >= len(stream))
        if not in_sync:
            st.warning(f"The API history is at step {current['history_step']} with {position:,} updates, past this "
                       "demo hour. Reset the API history to replay step 400 from the start.")
        if send:
            part = stream.iloc[position:position + int(batch)]
            payload = part[SEND_COLUMNS].astype(object).where(part[SEND_COLUMNS].notna(), None)
            result, error = api("POST", "/predict", json={"transactions": payload.to_dict("records"),
                                                          "explain": True})
            if error:
                st.error(f"API error: {error}")
            else:
                predictions = pd.DataFrame(result["predictions"])
                predictions["isFraud"] = part["isFraud"].to_numpy()
                predictions["amount"] = part["amount"].to_numpy()
                for record in predictions[predictions["decision"].isin(ALERTS)].to_dict("records"):
                    alerts[record["transaction_id"]] = record
                st.session_state["live_latency"] = result["latency_ms"] / len(part)
                position += len(part)
                api_health.clear()
        cols[3].progress(min(position / len(stream), 1.0) if in_sync else 0.0,
                         text=f"{position:,} / {len(stream):,} transactions sent" if in_sync else "out of sync")
        metrics = st.columns(4)
        metrics[0].metric("Scored (TRANSFER/CASH_OUT)", f"{int(in_scope[:position].sum()) if in_sync else 0:,}")
        metrics[1].metric("Alerts", f"{len(alerts):,}")
        if alerts and show_truth:
            metrics[2].metric("Frauds among alerts", f"{sum(a['isFraud'] for a in alerts.values()):,}")
        if "live_latency" in st.session_state:
            metrics[3].metric("Server time / transaction", f"{st.session_state['live_latency']:.2f} ms")
        if alerts:
            live = pd.DataFrame(list(alerts.values())).sort_values("score", ascending=False)
            live["tier"] = live["decision"].map(TIER_LABELS)
            live["top_reason"] = [parse_reasons(r)[0]["label"] if parse_reasons(r) else "" for r in live["reasons"]]
            st.dataframe(live[["transaction_id", "type", "amount", "tier", "score", "top_reason"]
                              + (["isFraud"] if show_truth else [])],
                         hide_index=True, width="stretch",
                         column_config={"score": st.column_config.ProgressColumn(
                             "Score", min_value=0.0, max_value=1.0, format="%.3f")})

    with tab_whatif:
        st.write("What-if scoring: the API computes recipient history but does **not** record this transaction.")
        with st.form("what-if"):
            a, b, c = st.columns(3)
            kind = a.selectbox("Type", ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"])
            amount = a.number_input("Amount", min_value=0.0, value=250_000.0, step=1000.0)
            step = a.number_input("Step (hour index)", min_value=0, value=int((health or {}).get("history_step", 399)) + 1)
            name_dest = b.text_input("Recipient (nameDest)", value="C1286084959")
            agent = b.selectbox("User agent", ["Android", "iOS", "Windows", "MacOS", "Linux", "Others"], index=4)
            mismatch = b.selectbox("Address mismatch", [0, 1], index=1)
            orig_age = c.number_input("Sender account age (days)", 1, 1200, 5)
            dest_age = c.number_input("Recipient account age (days)", 1, 1200, 20)
            failed = c.number_input("Failed attempts", 0, 10, 1)
            distance = c.number_input("IP-to-billing distance (km)", 0, 12000, 4500)
            submitted = st.form_submit_button("Score", type="primary")
        if submitted:
            transaction = {"transaction_id": "what-if", "step": int(step), "type": kind, "amount": amount,
                           "nameDest": name_dest, "user_agent": agent, "address_mismatch": int(mismatch),
                           "orig_account_age": int(orig_age), "dest_account_age": int(dest_age),
                           "failed_attempts": int(failed), "distance_to_billing": float(distance)}
            result, error = api("POST", "/predict", json={"transactions": [transaction], "update_history": False,
                                                          "explain": True, "return_features": True})
            if error:
                st.error(error)
            else:
                prediction = result["predictions"][0]
                if not prediction["in_scope"]:
                    st.info("Only TRANSFER and CASH_OUT payments are scored by this model.")
                else:
                    left, right = st.columns(2)
                    left.plotly_chart(score_gauge(prediction["score"], thresholds["review"],
                                                  thresholds["priority_review"]), width="stretch")
                    left.markdown(f"Decision: **{TIER_LABELS[prediction['decision']]}**")
                    with right:
                        st.subheader("Risk factors")
                        render_reasons(prediction.get("reasons") or [])
                        st.json(prediction["features"], expanded=False)


# ------------------------------------------------------------------- monitoring
@st.cache_data(show_spinner=False)
def load_monitoring():
    daily = {path.stem.removeprefix("daily_"): pd.read_csv(path) for path in sorted(MONITORING_DIR.glob("daily_*.csv"))}
    phases = {path.stem.removeprefix("phases_"): pd.read_csv(path) for path in sorted(MONITORING_DIR.glob("phases_*.csv"))}
    summary_path = MONITORING_DIR / "monitoring_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    config_path = MONITORING_DIR / "trigger_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    golden_path = MONITORING_DIR / "golden_set_check.json"
    golden = json.loads(golden_path.read_text(encoding="utf-8")) if golden_path.exists() else None
    return daily, phases, summary, config, golden


def page_monitoring():
    st.header("Model monitoring")
    daily, phases, summary, config, golden = load_monitoring()
    if not daily:
        st.warning("No monitoring output yet. Run scripts/run_monitoring.py.")
        return
    scenario = st.radio("Stream scenario", list(daily), horizontal=True,
                        index=list(daily).index("drift") if "drift" in daily else 0,
                        help="natural: the stream as generated · drift: normal → data drift → concept drift · "
                             "control: regenerated without drift")
    frame = daily[scenario]
    status_colors = {"ok": "#2e7d32", "warning": "#f9a825", "threshold_review": "#ef6c00", "retrain": "#c62828"}
    info = summary.get("scenarios", {}).get(scenario, {})
    triggers = info.get("triggers", {})
    cols = st.columns(4)
    cols[0].metric("Days monitored", triggers.get("windows", len(frame)))
    retrain = triggers.get("first_retrain")
    cols[1].metric("First retrain trigger", f"step {retrain['first_step']}" if retrain else "none",
                   retrain["phase"] if retrain else None, delta_color="off")
    cols[2].metric("Days needing retraining", triggers.get("status_counts", {}).get("retrain", 0))
    if golden:
        cols[3].metric("Golden set", "passed" if golden["passed"] else "FAILED",
                       f"max diff {golden['end_to_end_parity']['max_abs_difference']:.1e}", delta_color="off")

    perf = config.get("performance", {})
    chart = go.Figure()
    chart.add_scatter(x=frame["first_step"], y=frame["rolling_recall"], name="Recall (3-day)", mode="lines+markers")
    chart.add_scatter(x=frame["first_step"], y=frame["rolling_precision"], name="Precision (3-day)",
                      mode="lines+markers")
    chart.add_scatter(x=frame["first_step"], y=frame["drifted_feature_count"], name="Drifted features (right axis)",
                      mode="lines+markers", line=dict(dash="dot"), yaxis="y2")
    for value, label in ((perf.get("recall_warning"), "recall KPI"), (perf.get("recall_retrain"), "retrain floor")):
        if value:
            chart.add_hline(y=value, line_dash="dash", annotation_text=label, line_color="#c62828")
    chart.add_scatter(x=frame["first_step"], y=[1.05] * len(frame), mode="markers", name="status",
                      marker=dict(size=14, color=[status_colors[s] for s in frame["status"]], symbol="square"),
                      text=frame["status"], hovertext=frame["reasons"], hoverinfo="text")
    for phase, part in frame.groupby("phase", sort=False):
        chart.add_vrect(x0=part["first_step"].min(), x1=part["last_step"].max(), annotation_text=phase,
                        fillcolor={"normal": "green", "data_drift": "orange", "concept_drift": "red"}.get(phase, "grey"),
                        opacity=0.05, line_width=0)
    chart.update_layout(height=430, yaxis=dict(range=[0, 1.12], tickformat=".0%"),
                        yaxis2=dict(overlaying="y", side="right", range=[0, 12], dtick=2,
                                    title="features with PSI ≥ 0.25", showgrid=False),
                        legend=dict(orientation="h"), margin=dict(t=30), xaxis_title="Step at start of day")
    st.plotly_chart(chart, width="stretch")

    left, right = st.columns(2)
    alerts = px.bar(frame, x="first_step", y="alerts", color="phase", title="Alerts per day")
    capacity = config.get("capacity", {}).get("daily_alert_capacity")
    if capacity:
        alerts.add_hline(y=capacity, line_dash="dash", annotation_text="analyst capacity")
    left.plotly_chart(alerts, width="stretch")
    psi_columns = [column for column in frame.columns if column.startswith("psi_")]
    heat = px.imshow(frame[psi_columns].T.clip(upper=1.0), aspect="auto", color_continuous_scale="Reds",
                     labels=dict(x="day", y="feature", color="PSI"), title="PSI vs training data",
                     y=[column[4:] for column in psi_columns], x=frame["first_step"].astype(str))
    right.plotly_chart(heat, width="stretch")

    st.subheader("Trigger log")
    st.dataframe(frame[["first_step", "phase", "status", "rolling_recall", "rolling_precision",
                        "rolling_missed_amount_share", "alerts", "drifted_features", "max_psi", "score_psi",
                        "reasons"]],
                 hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.2f")
                                for c in ("rolling_recall", "rolling_precision", "rolling_missed_amount_share",
                                          "max_psi", "score_psi")})
    if scenario in phases:
        st.subheader("Performance by phase")
        table = phases[scenario][["phase", "first_step", "last_step", "scored", "frauds", "alerts", "precision",
                                  "recall", "missed_amount_share", "average_precision"]]
        st.dataframe(table, hide_index=True, width="stretch")

    reports = sorted((MONITORING_DIR / "evidently").glob(f"{scenario}_*.html"))
    if reports:
        st.subheader("Evidently reports")
        chosen = st.selectbox("Report", reports, format_func=lambda path: path.stem)
        # The report is generated by scripts/run_monitoring.py in this repository, not user input.
        st.iframe(chosen, height=900)
    with st.expander("Trigger thresholds"):
        st.json(config)


# ------------------------------------------------------------------- service status
def page_service():
    st.header("Service status")
    if not health:
        st.error(f"API at {API_URL} is unreachable: {health_error}")
        return
    cols = st.columns(4)
    cols[0].metric("Model", health["model_version"])
    cols[1].metric("History step", health["history_step"])
    cols[2].metric("Recipients in memory", f"{health['recipients']:,}")
    metrics, _ = api("GET", "/metrics")
    if metrics:
        cols[3].metric("Alert rate since start", f"{(metrics['alert_rate'] or 0):.2%}")
        st.json(metrics)
    if model:
        st.subheader("Offline metrics at the deployed threshold")
        st.dataframe(pd.DataFrame(model["offline_metrics"]).T[
            ["rows", "frauds", "alerts", "frauds_detected", "precision", "recall", "average_precision",
             "missed_fraud_amount_fraction"]], width="stretch")
        st.json({key: model[key] for key in ("scope", "input_columns", "thresholds", "threshold_source")})


{"Review queue": page_review_queue, "Live scoring": page_live_scoring, "Monitoring": page_monitoring,
 "Service status": page_service}[page]()
