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
from typing import Literal

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # the pickled pipeline imports src.fraud.models.catboost
    sys.path.insert(0, str(ROOT))

from fastapi import Depends, FastAPI, Header, HTTPException  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

from app.api.service import FraudScorer  # noqa: E402

logger = logging.getLogger("fraud-api")
MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT / "models"))
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN")
TransactionType = Literal["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]


class Transaction(BaseModel):
    """One payment, with the Kaggle fields and the six generated context fields."""

    model_config = ConfigDict(json_schema_extra={"example": {
        "transaction_id": "T6362000", "step": 400, "type": "TRANSFER", "amount": 181000.0,
        "nameOrig": "C1305486145", "nameDest": "C553264065", "user_agent": "Linux",
        "orig_account_age": 3, "dest_account_age": 12, "address_mismatch": 1,
        "failed_attempts": 1, "distance_to_billing": 5400,
    }})

    transaction_id: str | None = Field(default=None, max_length=64)
    step: int = Field(ge=0, description="Hour index since the start of the simulation")
    type: TransactionType
    amount: float = Field(ge=0)
    nameOrig: str | None = Field(default=None, max_length=64)
    nameDest: str = Field(min_length=1, max_length=64)
    user_agent: str | None = Field(default=None, max_length=32)
    orig_account_age: int | None = Field(default=None, ge=0)
    dest_account_age: int | None = Field(default=None, ge=0)
    address_mismatch: int | None = Field(default=None, ge=0, le=1)
    failed_attempts: int | None = Field(default=None, ge=0)
    distance_to_billing: float | None = Field(default=None, ge=0)


class PredictRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=20_000)
    update_history: bool = Field(
        default=True,
        description="Add the transactions to recipient history. Use false for what-if scoring.",
    )
    explain: bool = Field(default=False, description="Return the top risk factors for flagged transactions")
    return_features: bool = Field(default=False, description="Return the engineered model inputs")


class Reason(BaseModel):
    feature: str
    label: str
    value: float | int | str | None
    contribution: float


class Prediction(BaseModel):
    transaction_id: str | None
    step: int
    type: str
    in_scope: bool
    score: float | None
    decision: Literal["approve", "review", "priority_review", "not_scored"]
    reasons: list[Reason] | None = None
    features: dict | None = None


class PredictResponse(BaseModel):
    model_version: str
    history_step: int
    history_updated: bool
    latency_ms: float
    predictions: list[Prediction]


class EngineeredRow(BaseModel):
    amount_log: float
    type: TransactionType
    hour_sin: float
    hour_cos: float
    dest_prior_count: int = Field(ge=0)
    dest_recv_24h: int = Field(ge=0)
    user_agent: str | None = None
    orig_account_age: float | None = None
    dest_account_age: float | None = None
    address_mismatch: int | None = Field(default=None, ge=0, le=1)
    failed_attempts: float | None = None
    distance_to_billing: float | None = None


class FeaturesRequest(BaseModel):
    rows: list[EngineeredRow] = Field(min_length=1, max_length=20_000)


class FeaturesResponse(BaseModel):
    model_version: str
    scores: list[float]
    decisions: list[str]


scorer: FraudScorer | None = None


@asynccontextmanager
async def lifespan(_app):
    global scorer
    scorer = FraudScorer(MODELS_DIR)
    if not ADMIN_TOKEN:
        logger.warning("ADMIN_TOKEN is not set: /admin endpoints are open. Set it before a public deploy.")
    yield


app = FastAPI(
    title="E-commerce Payment Fraud Scoring API",
    version="1.0.0",
    description="Scores TRANSFER and CASH_OUT payments with the CatBoost handoff model. "
    "Recipient history is kept in memory and updated in arrival order.",
    lifespan=lifespan,
)


def get_scorer() -> FraudScorer:
    if scorer is None:
        raise HTTPException(503, "Model is not loaded")
    return scorer


def require_admin(x_admin_token: str | None = Header(default=None)):
    if ADMIN_TOKEN and not (x_admin_token and secrets.compare_digest(x_admin_token, ADMIN_TOKEN)):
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
    return service.stats.summary()


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest, service: FraudScorer = Depends(get_scorer)):
    rows = [transaction.model_dump() for transaction in request.transactions]
    try:
        predictions, summary = service.score_transactions(
            rows, update_history=request.update_history, explain=request.explain,
            return_features=request.return_features,
        )
    except ValueError as error:
        raise HTTPException(409 if "chronological" in str(error) or "already at step" in str(error) else 422,
                            str(error)) from error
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
