"""Page views for the fraud review queue and monitoring dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.client import (
    api_health,
    api_request,
    load_decisions,
    load_monitoring,
    load_queue,
    queue_source,
    save_decision,
)
from ui.components import (
    alerts_per_day_chart,
    monitoring_overview_chart,
    parse_reasons,
    psi_heatmap_chart,
    render_html_report,
    render_reasons,
    score_gauge,
)
from ui.config import (
    ALERTS,
    DECISIONS_FILE,
    GOLDEN_STREAM,
    MONITORING_DIR,
    ROOT,
    SEND_COLUMNS,
    TIER_LABELS,
    get_admin_token,
    get_api_url,
)


def page_review_queue(*, thresholds: dict, analyst: str, show_truth: bool) -> None:
    source = queue_source()
    st.header("Analyst review queue")
    if source is None:
        st.warning("No replay log found. Run scripts/replay_stream.py or add the sample queue file.")
        return

    queue = load_queue(str(source))
    decisions = load_decisions()
    display_source = source.relative_to(ROOT) if source.is_relative_to(ROOT) else source
    st.caption(f"Source: `{display_source}` · {len(queue):,} scored transactions")

    filters = st.columns([2, 2, 2, 1])
    phases = sorted(queue["phase"].dropna().unique()) if "phase" in queue else []
    chosen_phases = filters[0].multiselect("Phase", phases, default=phases)
    days = sorted(queue["day"].unique())
    if len(days) > 1:
        day_range = filters[1].select_slider("Day", options=days, value=(days[0], days[-1]))
    else:
        day_range = (days[0], days[0])
        filters[1].caption(f"Day {days[0]}")
    tiers = filters[2].multiselect("Tier", ["Priority review", "Review"], default=["Priority review", "Review"])
    only_open = filters[3].toggle("Open only", value=True)

    alerts = queue[
        queue["decision"].isin(ALERTS) & queue["tier"].isin(tiers) & queue["day"].between(*day_range)
    ]
    if phases:
        alerts = alerts[alerts["phase"].isin(chosen_phases)]
    alerts = alerts.merge(decisions[["transaction_id", "outcome"]], on="transaction_id", how="left")
    reviewed = alerts["outcome"].notna()

    metrics = st.columns(5)
    metrics[0].metric("Alerts in view", f"{len(alerts):,}")
    metrics[1].metric("Priority", f"{(alerts['decision'] == 'priority_review').sum():,}")
    metrics[2].metric("Reviewed", f"{reviewed.sum():,}")
    confirmed = (alerts["outcome"] == "Confirmed fraud").sum()
    metrics[3].metric(
        "Confirmed fraud",
        f"{confirmed:,}",
        f"{confirmed / reviewed.sum():.0%} of reviewed" if reviewed.any() else None,
    )
    if show_truth:
        metrics[4].metric("Precision (simulated truth)", f"{alerts['isFraud'].mean():.0%}" if len(alerts) else "–")

    view = alerts[~reviewed] if only_open else alerts
    view = view.sort_values(["decision", "score"], ascending=[True, False])
    table = view[
        ["transaction_id", "day", "hour", "phase", "type", "amount", "tier", "score", "outcome"]
        + (["isFraud"] if show_truth else [])
    ].head(500)
    st.caption("Sorted by tier and score; showing the first 500. Select a row to review it.")
    selection = st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=330,
        on_select="rerun",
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
        st.plotly_chart(
            score_gauge(float(record["score"]), thresholds["review"], thresholds["priority_review"]),
            width="stretch",
        )
        st.markdown(
            f"**{TIER_LABELS[record['decision']]}** · {record['type']} · "
            f"**{record['amount']:,.2f}** · day {record['day']}, {record['hour']:02d}:00"
        )
        st.caption(f"{record.get('nameOrig', '?')} → {record.get('nameDest', '?')} · phase {record.get('phase', '–')}")
        if show_truth:
            st.markdown("Ground truth: " + ("🔴 **fraud**" if record["isFraud"] else "🟢 legitimate"))
    with middle:
        st.subheader("Why it was flagged")
        render_reasons(parse_reasons(record.get("reasons")))
        feature_columns = [column for column in record.index if column.startswith("f_")]
        details = pd.DataFrame(
            {"feature": [c[2:] for c in feature_columns], "value": [record[c] for c in feature_columns]}
        )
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


def page_live_scoring(*, health: dict | None, thresholds: dict, show_truth: bool) -> None:
    st.header("Live scoring")
    tab_replay, tab_whatif = st.tabs(["Replay the next transactions", "Score a single transaction"])
    with tab_replay:
        _render_live_replay(show_truth=show_truth)
    with tab_whatif:
        _render_whatif_form(health=health, thresholds=thresholds)


def _render_live_replay(*, show_truth: bool) -> None:
    st.write(
        "Sends the first stream hour (step 400) to the API in arrival order. The API updates recipient "
        "history after each transaction, exactly as in production. Reset the API history to start over."
    )
    if not GOLDEN_STREAM.exists():
        st.warning("tests/golden/golden_stream.parquet is missing.")
        return

    stream = pd.read_parquet(GOLDEN_STREAM)
    in_scope = stream["type"].isin(["TRANSFER", "CASH_OUT"]).to_numpy()
    current, error = api_request("GET", "/health")
    if error:
        st.error(f"API unreachable: {error}")
        return

    position = int(current["history_updates"])
    in_sync = current["history_step"] <= int(stream["step"].iloc[0]) and position <= len(stream)
    alerts = st.session_state.setdefault("live_alerts", {})
    cols = st.columns([1, 1, 1, 2])
    batch = cols[0].number_input("Batch size", 50, 5000, 500, step=50)
    admin_token = get_admin_token()
    if cols[1].button("Reset API history"):
        headers = {"X-Admin-Token": admin_token} if admin_token else {}
        _, reset_error = api_request("POST", "/admin/reset", headers=headers)
        if reset_error:
            st.error(reset_error)
        else:
            st.session_state["live_alerts"] = {}
            st.session_state.pop("live_latency", None)
            api_health.clear()
            st.rerun()

    send = cols[2].button("Send next batch", type="primary", disabled=not in_sync or position >= len(stream))
    if not in_sync:
        st.warning(
            f"The API history is at step {current['history_step']} with {position:,} updates, past this "
            "demo hour. Reset the API history to replay step 400 from the start."
        )
    if send:
        part = stream.iloc[position : position + int(batch)]
        payload = part[SEND_COLUMNS].astype(object).where(part[SEND_COLUMNS].notna(), None)
        result, call_error = api_request(
            "POST", "/predict", json={"transactions": payload.to_dict("records"), "explain": True}
        )
        if call_error:
            st.error(f"API error: {call_error}")
        else:
            predictions = pd.DataFrame(result["predictions"])
            predictions["isFraud"] = part["isFraud"].to_numpy()
            predictions["amount"] = part["amount"].to_numpy()
            for record in predictions[predictions["decision"].isin(ALERTS)].to_dict("records"):
                alerts[record["transaction_id"]] = record
            st.session_state["live_latency"] = result["latency_ms"] / len(part)
            position += len(part)
            api_health.clear()

    cols[3].progress(
        min(position / len(stream), 1.0) if in_sync else 0.0,
        text=f"{position:,} / {len(stream):,} transactions sent" if in_sync else "out of sync",
    )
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
        st.dataframe(
            live[
                ["transaction_id", "type", "amount", "tier", "score", "top_reason"]
                + (["isFraud"] if show_truth else [])
            ],
            hide_index=True,
            width="stretch",
            column_config={
                "score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.3f")
            },
        )


def _render_whatif_form(*, health: dict | None, thresholds: dict) -> None:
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
    if not submitted:
        return

    transaction = {
        "transaction_id": "what-if",
        "step": int(step),
        "type": kind,
        "amount": amount,
        "nameDest": name_dest,
        "user_agent": agent,
        "address_mismatch": int(mismatch),
        "orig_account_age": int(orig_age),
        "dest_account_age": int(dest_age),
        "failed_attempts": int(failed),
        "distance_to_billing": float(distance),
    }
    result, error = api_request(
        "POST",
        "/predict",
        json={"transactions": [transaction], "update_history": False, "explain": True, "return_features": True},
    )
    if error:
        st.error(error)
        return

    prediction = result["predictions"][0]
    if not prediction["in_scope"]:
        st.info("Only TRANSFER and CASH_OUT payments are scored by this model.")
        return

    left, right = st.columns(2)
    left.plotly_chart(
        score_gauge(prediction["score"], thresholds["review"], thresholds["priority_review"]),
        width="stretch",
    )
    left.markdown(f"Decision: **{TIER_LABELS[prediction['decision']]}**")
    with right:
        st.subheader("Risk factors")
        render_reasons(prediction.get("reasons") or [])
        st.json(prediction["features"], expanded=False)


def page_monitoring() -> None:
    st.header("Model monitoring")
    daily, phases, summary, config, golden = load_monitoring()
    if not daily:
        st.warning("No monitoring output yet. Run scripts/run_monitoring.py.")
        return

    scenario = st.radio(
        "Stream scenario",
        list(daily),
        horizontal=True,
        index=list(daily).index("drift") if "drift" in daily else 0,
        help="natural: the stream as generated · drift: normal → data drift → concept drift · "
        "control: regenerated without drift",
    )
    frame = daily[scenario]
    info = summary.get("scenarios", {}).get(scenario, {})
    triggers = info.get("triggers", {})

    cols = st.columns(4)
    cols[0].metric("Days monitored", triggers.get("windows", len(frame)))
    retrain = triggers.get("first_retrain")
    cols[1].metric(
        "First retrain trigger",
        f"step {retrain['first_step']}" if retrain else "none",
        retrain["phase"] if retrain else None,
        delta_color="off",
    )
    cols[2].metric("Days needing retraining", triggers.get("status_counts", {}).get("retrain", 0))
    if golden:
        cols[3].metric(
            "Golden set",
            "passed" if golden["passed"] else "FAILED",
            f"max diff {golden['end_to_end_parity']['max_abs_difference']:.1e}",
            delta_color="off",
        )

    st.plotly_chart(monitoring_overview_chart(frame, config), width="stretch")

    left, right = st.columns(2)
    left.plotly_chart(alerts_per_day_chart(frame, config), width="stretch")
    right.plotly_chart(psi_heatmap_chart(frame), width="stretch")

    st.subheader("Trigger log")
    st.dataframe(
        frame[
            [
                "first_step",
                "phase",
                "status",
                "rolling_recall",
                "rolling_precision",
                "rolling_missed_amount_share",
                "alerts",
                "drifted_features",
                "max_psi",
                "score_psi",
                "reasons",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            column: st.column_config.NumberColumn(format="%.2f")
            for column in (
                "rolling_recall",
                "rolling_precision",
                "rolling_missed_amount_share",
                "max_psi",
                "score_psi",
            )
        },
    )
    if scenario in phases:
        st.subheader("Performance by phase")
        table = phases[scenario][
            [
                "phase",
                "first_step",
                "last_step",
                "scored",
                "frauds",
                "alerts",
                "precision",
                "recall",
                "missed_amount_share",
                "average_precision",
            ]
        ]
        st.dataframe(table, hide_index=True, width="stretch")

    reports = sorted((MONITORING_DIR / "evidently").glob(f"{scenario}_*.html"))
    if reports:
        st.subheader("Evidently reports")
        chosen = st.selectbox("Report", reports, format_func=lambda path: path.stem)
        render_html_report(chosen, height=900)
    with st.expander("Trigger thresholds"):
        st.json(config)


def page_service(*, health: dict | None, health_error: str | None, model: dict | None) -> None:
    st.header("Service status")
    api_url = get_api_url()
    if not health:
        st.error(f"API at {api_url} is unreachable: {health_error}")
        return

    st.caption(f"Connected endpoint: `{api_url}` ([API docs]({api_url}/docs))")
    cols = st.columns(4)
    cols[0].metric("Model", health["model_version"])
    cols[1].metric("History step", health["history_step"])
    cols[2].metric("Recipients in memory", f"{health['recipients']:,}")
    metrics, _ = api_request("GET", "/metrics")
    if metrics:
        cols[3].metric("Alert rate since start", f"{(metrics['alert_rate'] or 0):.2%}")
        st.json(metrics)
    if model:
        st.subheader("Offline metrics at the deployed threshold")
        st.dataframe(
            pd.DataFrame(model["offline_metrics"]).T[
                [
                    "rows",
                    "frauds",
                    "alerts",
                    "frauds_detected",
                    "precision",
                    "recall",
                    "average_precision",
                    "missed_fraud_amount_fraction",
                ]
            ],
            width="stretch",
        )
        st.json({key: model[key] for key in ("scope", "input_columns", "thresholds", "threshold_source")})
