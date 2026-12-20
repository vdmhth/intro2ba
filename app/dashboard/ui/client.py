"""HTTP client, data loaders and decision storage for the fraud dashboard."""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from ui.config import (
    DECISIONS_FILE,
    MONITORING_DIR,
    ROOT,
    SAMPLE_QUEUE,
    TIER_LABELS,
    get_api_url,
    setting,
)


def api_request(method: str, path: str, **kwargs):
    """Send an HTTP request to the scoring API and return (json, error)."""
    try:
        response = requests.request(method, get_api_url() + path, timeout=60, **kwargs)
        response.raise_for_status()
        return response.json(), None
    except requests.RequestException as error:
        detail = getattr(getattr(error, "response", None), "text", "") or str(error)
        return None, detail[:500]


@st.cache_data(ttl=3, show_spinner=False)
def api_health():
    return api_request("GET", "/health")


@st.cache_data(ttl=300, show_spinner=False)
def api_model():
    return api_request("GET", "/model")


@st.cache_data(show_spinner="Loading review queue…")
def load_queue(path: str) -> pd.DataFrame:
    frame = pd.read_parquet(path)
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


def _decisions_path() -> Path:
    for candidate in (DECISIONS_FILE, Path(tempfile.gettempdir()) / "analyst_decisions.csv"):
        try:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            return candidate
        except OSError:
            continue
    return Path(tempfile.gettempdir()) / "analyst_decisions.csv"


def load_decisions() -> pd.DataFrame:
    path = _decisions_path()
    if path.exists():
        return pd.read_csv(path, dtype={"transaction_id": str})
    return pd.DataFrame(columns=["transaction_id", "outcome", "note", "analyst", "reviewed_at"])


def save_decision(transaction_id: str, outcome: str, note: str, analyst: str) -> None:
    decisions = load_decisions()
    decisions = decisions[decisions["transaction_id"] != transaction_id]
    row = pd.DataFrame(
        [
            {
                "transaction_id": transaction_id,
                "outcome": outcome,
                "note": note,
                "analyst": analyst,
                "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        ]
    )
    path = _decisions_path()
    pd.concat([decisions, row], ignore_index=True).to_csv(path, index=False)


@st.cache_data(show_spinner=False)
def load_monitoring():
    daily = {path.stem.removeprefix("daily_"): pd.read_csv(path) for path in sorted(MONITORING_DIR.glob("daily_*.csv"))}
    phases = {
        path.stem.removeprefix("phases_"): pd.read_csv(path) for path in sorted(MONITORING_DIR.glob("phases_*.csv"))
    }
    summary_path = MONITORING_DIR / "monitoring_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    config_path = MONITORING_DIR / "trigger_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    golden_path = MONITORING_DIR / "golden_set_check.json"
    golden = json.loads(golden_path.read_text(encoding="utf-8")) if golden_path.exists() else None
    return daily, phases, summary, config, golden
