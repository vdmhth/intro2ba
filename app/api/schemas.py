"""Pydantic request and response schemas for the fraud scoring API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TransactionType = Literal["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
DecisionType = Literal["approve", "review", "priority_review", "not_scored"]


class Transaction(BaseModel):
    """One payment, with the Kaggle fields and the six generated context fields."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "transaction_id": "T6362000",
                "step": 400,
                "type": "TRANSFER",
                "amount": 181000.0,
                "nameOrig": "C1305486145",
                "nameDest": "C553264065",
                "user_agent": "Linux",
                "orig_account_age": 3,
                "dest_account_age": 12,
                "address_mismatch": 1,
                "failed_attempts": 1,
                "distance_to_billing": 5400,
            }
        }
    )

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
    decision: DecisionType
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
