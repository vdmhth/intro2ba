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

import sys
from pathlib import Path

import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from ui.client import api_health, api_model  # noqa: E402
from ui.config import DEFAULT_THRESHOLDS, get_api_url  # noqa: E402
from ui.views import (  # noqa: E402
    page_live_scoring,
    page_monitoring,
    page_review_queue,
    page_service,
)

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


def main() -> None:
    health, health_error = api_health()
    model, _ = api_model()
    thresholds = (model or {}).get("thresholds", DEFAULT_THRESHOLDS)

    with st.sidebar:
        st.title("🛡️ Fraud operations")
        page = st.radio("Page", ["Review queue", "Live scoring", "Monitoring", "Service status"])
        st.divider()
        if health:
            st.success(f"API online · {health['model_version']}")
            st.caption(f"History at step {health['history_step']} · {health['history_updates']:,} updates")
        else:
            st.error("API unreachable")
            st.caption(get_api_url())
        st.caption(f"Review threshold {thresholds['review']:.3f} · priority {thresholds['priority_review']:.3f}")
        analyst = st.text_input("Analyst", value="analyst-1")
        show_truth = st.toggle(
            "Show simulated ground truth",
            value=True,
            help="The stream is simulated, so the true label is known. Hide it for a blind review.",
        )

    if page == "Review queue":
        page_review_queue(thresholds=thresholds, analyst=analyst, show_truth=show_truth)
    elif page == "Live scoring":
        page_live_scoring(health=health, thresholds=thresholds, show_truth=show_truth)
    elif page == "Monitoring":
        page_monitoring()
    else:
        page_service(health=health, health_error=health_error, model=model)


if __name__ == "__main__":
    main()
