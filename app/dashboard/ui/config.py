"""Configuration and constants for the fraud review queue dashboard."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
SAMPLE_QUEUE = ROOT / "app" / "dashboard" / "sample" / "review_queue.parquet"
MONITORING_DIR = ROOT / "reports" / "monitoring"
GOLDEN_STREAM = ROOT / "tests" / "golden" / "golden_stream.parquet"
DECISIONS_FILE = Path(os.environ.get("DECISIONS_FILE", ROOT / "data" / "stream" / "analyst_decisions.csv"))

ALERTS = ("review", "priority_review")
TIER_LABELS = {
    "priority_review": "Priority review",
    "review": "Review",
    "approve": "Approve",
    "not_scored": "Not scored",
}
STATUS_COLORS = {
    "ok": "#2e7d32",
    "warning": "#f9a825",
    "threshold_review": "#ef6c00",
    "retrain": "#c62828",
}
SEND_COLUMNS = [
    "transaction_id",
    "step",
    "type",
    "amount",
    "nameOrig",
    "nameDest",
    "user_agent",
    "orig_account_age",
    "dest_account_age",
    "address_mismatch",
    "failed_attempts",
    "distance_to_billing",
]
DEFAULT_THRESHOLDS = {"review": 0.1726, "priority_review": 0.3877}


def setting(name: str, default: str | None = None) -> str | None:
    """Read a dashboard setting from environment variables or Streamlit secrets."""
    if name in os.environ:
        value = os.environ[name].strip()
        return value if value else default
    try:
        value = st.secrets[name]
        return str(value).strip() if value is not None else default
    except Exception:
        return default


def get_api_url() -> str:
    return (setting("API_URL", "http://localhost:8000") or "http://localhost:8000").rstrip("/")


def get_admin_token() -> str | None:
    return setting("ADMIN_TOKEN")
