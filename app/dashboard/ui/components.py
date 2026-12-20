"""Reusable Plotly charts and UI helpers for the fraud dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from ui.config import STATUS_COLORS


def parse_reasons(value) -> list[dict]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, str):
        return json.loads(value)
    return list(value)


def render_reasons(reasons: list[dict]) -> None:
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


def score_gauge(score: float, review: float, priority: float) -> go.Figure:
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score * 100,
            number={"suffix": "%", "valueformat": ".1f"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#37474f"},
                "steps": [
                    {"range": [0, review * 100], "color": "#e8f5e9"},
                    {"range": [review * 100, priority * 100], "color": "#fff3e0"},
                    {"range": [priority * 100, 100], "color": "#ffebee"},
                ],
            },
            title={"text": "Fraud score"},
        )
    )
    figure.update_layout(height=220, margin=dict(l=10, r=10, t=40, b=0))
    return figure


def monitoring_overview_chart(frame: pd.DataFrame, config: dict) -> go.Figure:
    perf = config.get("performance", {})
    chart = go.Figure()
    chart.add_scatter(x=frame["first_step"], y=frame["rolling_recall"], name="Recall (3-day)", mode="lines+markers")
    chart.add_scatter(
        x=frame["first_step"], y=frame["rolling_precision"], name="Precision (3-day)", mode="lines+markers"
    )
    chart.add_scatter(
        x=frame["first_step"],
        y=frame["drifted_feature_count"],
        name="Drifted features (right axis)",
        mode="lines+markers",
        line=dict(dash="dot"),
        yaxis="y2",
    )
    for value, label in ((perf.get("recall_warning"), "recall KPI"), (perf.get("recall_retrain"), "retrain floor")):
        if value:
            chart.add_hline(y=value, line_dash="dash", annotation_text=label, line_color="#c62828")
    chart.add_scatter(
        x=frame["first_step"],
        y=[1.05] * len(frame),
        mode="markers",
        name="status",
        marker=dict(size=14, color=[STATUS_COLORS.get(s, "#546e7a") for s in frame["status"]], symbol="square"),
        text=frame["status"],
        hovertext=frame["reasons"],
        hoverinfo="text",
    )
    phase_fills = {"normal": "green", "data_drift": "orange", "concept_drift": "red"}
    for phase, part in frame.groupby("phase", sort=False):
        chart.add_vrect(
            x0=part["first_step"].min(),
            x1=part["last_step"].max(),
            annotation_text=phase,
            fillcolor=phase_fills.get(phase, "grey"),
            opacity=0.05,
            line_width=0,
        )
    chart.update_layout(
        height=430,
        yaxis=dict(range=[0, 1.12], tickformat=".0%"),
        yaxis2=dict(
            overlaying="y",
            side="right",
            range=[0, 12],
            dtick=2,
            title="features with PSI ≥ 0.25",
            showgrid=False,
        ),
        legend=dict(orientation="h"),
        margin=dict(t=30),
        xaxis_title="Step at start of day",
    )
    return chart


def alerts_per_day_chart(frame: pd.DataFrame, config: dict) -> go.Figure:
    figure = px.bar(frame, x="first_step", y="alerts", color="phase", title="Alerts per day")
    capacity = config.get("capacity", {}).get("daily_alert_capacity")
    if capacity:
        figure.add_hline(y=capacity, line_dash="dash", annotation_text="analyst capacity")
    return figure


def psi_heatmap_chart(frame: pd.DataFrame) -> go.Figure:
    psi_columns = [column for column in frame.columns if column.startswith("psi_")]
    return px.imshow(
        frame[psi_columns].T.clip(upper=1.0),
        aspect="auto",
        color_continuous_scale="Reds",
        labels=dict(x="day", y="feature", color="PSI"),
        title="PSI vs training data",
        y=[column[4:] for column in psi_columns],
        x=frame["first_step"].astype(str),
    )


def render_html_report(report_path: Path, height: int = 900) -> None:
    """Embed a locally generated Evidently HTML report."""
    if hasattr(st, "iframe"):
        st.iframe(report_path, height=height)
    else:
        components.html(report_path.read_text(encoding="utf-8"), height=height, scrolling=True)
