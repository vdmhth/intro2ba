"""FastAPI service that scores payment transactions in real time.

Run from the repository root:
    uvicorn app.api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import os
import secrets
import sys
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # the pickled pipeline imports src.fraud.models.catboost
    sys.path.insert(0, str(ROOT))

from fastapi import Depends, FastAPI, Header, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from app.api.schemas import (  # noqa: E402
    EngineeredRow,
    FeaturesRequest,
    FeaturesResponse,
    Prediction,
    PredictRequest,
    PredictResponse,
    Reason,
    Transaction,
    TransactionType,
)
from app.api.service import FraudScorer  # noqa: E402

__all__ = [
    "app",
    "EngineeredRow",
    "FeaturesRequest",
    "FeaturesResponse",
    "Prediction",
    "PredictRequest",
    "PredictResponse",
    "Reason",
    "Transaction",
    "TransactionType",
]

logger = logging.getLogger("fraud-api")
MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT / "models"))
scorer: FraudScorer | None = None


def _configured_admin_token() -> str | None:
    token = os.environ.get("ADMIN_TOKEN", "").strip()
    return token or None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global scorer
    scorer = FraudScorer(MODELS_DIR)
    if not _configured_admin_token():
        logger.warning("ADMIN_TOKEN is not set: /admin endpoints are open. Set it before a public deploy.")
    yield


app = FastAPI(
    title="E-commerce Payment Fraud Scoring API",
    version="1.0.0",
    description=(
        "Scores TRANSFER and CASH_OUT payments with the CatBoost handoff model. "
        "Recipient history is kept in memory and updated in arrival order."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def get_scorer() -> FraudScorer:
    if scorer is None:
        raise HTTPException(503, "Model is not loaded")
    return scorer


def require_admin(x_admin_token: str | None = Header(default=None)):
    expected = _configured_admin_token()
    if expected and not (x_admin_token and secrets.compare_digest(x_admin_token, expected)):
        raise HTTPException(401, "Missing or invalid X-Admin-Token")


@app.get("/", include_in_schema=False)
def root():
    return {"service": "fraud-scoring-api", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health(service: FraudScorer = Depends(get_scorer)):
    return {
        "status": "ok",
        "model_version": service.model_version,
        "history_step": service.history.last_step,
        "history_snapshot_step": service.history.snapshot_step,
        "history_updates": service.history.updates,
        "recipients": service.history.recipients,
    }


@app.get("/model")
def model_info(service: FraudScorer = Depends(get_scorer)):
    meta = service.metadata
    return {
        "model_version": service.model_version,
        "model": meta["model"],
        "scope": sorted(service.scope),
        "input_columns": service.columns,
        "thresholds": service.config["thresholds"],
        "threshold_source": service.config["threshold_source"],
        "periods": service.config["periods"],
        "offline_metrics": {period: meta[period] for period in ("validation", "test", "stream")},
    }


@app.get("/metrics")
def metrics(service: FraudScorer = Depends(get_scorer)):
    return service.stats_summary()


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest, service: FraudScorer = Depends(get_scorer)):
    rows = [transaction.model_dump() for transaction in request.transactions]
    try:
        predictions, summary = service.score_transactions(
            rows,
            update_history=request.update_history,
            explain=request.explain,
            return_features=request.return_features,
        )
    except ValueError as error:
        message = str(error)
        status = 409 if "chronological" in message or "already at step" in message else 422
        raise HTTPException(status, message) from error
    return {**summary, "predictions": predictions}


@app.post("/predict/features", response_model=FeaturesResponse)
def predict_features(request: FeaturesRequest, service: FraudScorer = Depends(get_scorer)):
    scores = service.score_features([row.model_dump() for row in request.rows])
    return {
        "model_version": service.model_version,
        "scores": scores,
        "decisions": [service.decision(score) for score in scores],
    }


@app.post("/admin/reset", dependencies=[Depends(require_admin)])
def reset_history(service: FraudScorer = Depends(get_scorer)):
    """Return recipient history to the snapshot, e.g. before a replay or a golden-set check."""
    with service.lock:
        service.history.reset()
        return {"history_step": service.history.last_step, "history_updates": service.history.updates}
