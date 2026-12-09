"""Seeded generator for the six synthetic context fields, with drift parameters.

The distributions follow ``notebooks/data_generation/generate_fake_data.ipynb``
(see ``docs/data_dictionary.md``). ``DriftParams()`` reproduces that baseline.
The stream scenarios change these parameters for selected periods to simulate
data drift (the population changes) and concept drift (the relationship between
the fields and fraud changes).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

USER_AGENTS = ("Android", "iOS", "Windows", "MacOS", "Linux", "Others")
CONTEXT_COLUMNS = (
    "user_agent",
    "failed_attempts",
    "distance_to_billing",
    "orig_account_age",
    "dest_account_age",
    "address_mismatch",
)


@dataclass(frozen=True)
class GroupParams:
    """Generation parameters for one class (legitimate or fraudulent rows)."""

    user_agent_weights: tuple[float, ...]
    failed_attempts_mean: float
    # Probability of a local (0 km), regional (750-2000 km) and distant (2067-12000 km) billing address.
    distance_probs: tuple[float, float, float]
    # "uniform" draws ages in [1, max_account_age); "new" skews towards 1 (triangular, mode 1).
    account_age: str
    address_mismatch_rate: float


@dataclass(frozen=True)
class DriftParams:
    legit: GroupParams = GroupParams(
        user_agent_weights=(0.35525, 0.13475, 0.37975, 0.09188, 0.01837, 0.02),
        failed_attempts_mean=0.065,
        distance_probs=(0.65, 0.30, 0.05),
        account_age="uniform",
        address_mismatch_rate=0.05,
    )
    fraud: GroupParams = GroupParams(
        user_agent_weights=(0.325, 0.05, 0.25, 0.015, 0.225, 0.135),
        failed_attempts_mean=0.26,
        distance_probs=(0.45, 0.30, 0.25),
        account_age="new",
        address_mismatch_rate=0.13,
    )
    max_account_age: int = 1200
    # Multiplies amounts and balances, e.g. 1.25 for a 25% increase in basket value.
    amount_scale: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


BASELINE = DriftParams()

# Data drift: the customer base changes, while fraudsters behave as before.
# A mobile-first campaign brings in new, younger accounts, more cross-border
# buyers, higher basket values and a payment gateway with more retries.
DATA_DRIFT = replace(
    BASELINE,
    legit=GroupParams(
        user_agent_weights=(0.47, 0.25, 0.19, 0.05, 0.02, 0.02),
        failed_attempts_mean=0.14,
        distance_probs=(0.45, 0.40, 0.15),
        account_age="new",
        address_mismatch_rate=0.08,
    ),
    amount_scale=1.25,
)

# Concept drift: legitimate customers are unchanged, but fraudsters adapt.
# Account takeover of aged accounts, residential proxies near the billing
# address and mainstream devices make fraud look like legitimate traffic.
CONCEPT_DRIFT = replace(BASELINE, fraud=BASELINE.legit)

PRESETS = {"baseline": BASELINE, "data_drift": DATA_DRIFT, "concept_drift": CONCEPT_DRIFT}


def _account_ages(rng, group: GroupParams, size: int, max_age: int) -> np.ndarray:
    if group.account_age == "uniform":
        return rng.integers(1, max_age, size=size)
    if group.account_age == "new":
        return rng.triangular(1, 1, max_age, size=size).astype(np.int64)
    raise ValueError(f"Unknown account age distribution: {group.account_age}")


def _per_account(rng, names_legit, names_fraud, draw_legit, draw_fraud, combine):
    """Assign one value per account; accounts in both classes combine both draws."""
    legit = pd.Series(draw_legit(len(names_legit)), index=names_legit)
    fraud = pd.Series(draw_fraud(len(names_fraud)), index=names_fraud)
    both = pd.concat([legit, fraud])
    return both.groupby(level=0).agg(combine)


def generate_context(transactions: pd.DataFrame, params: DriftParams = BASELINE, *,
                     seed: int | None = None) -> pd.DataFrame:
    """Return the six context columns for ``transactions`` (needs isFraud, nameOrig, nameDest)."""
    rng = np.random.default_rng(seed)
    fraud = transactions["isFraud"].to_numpy(dtype=bool)
    n = len(transactions)
    out = pd.DataFrame(index=transactions.index)

    agent = np.empty(n, dtype=object)
    for mask, group in ((~fraud, params.legit), (fraud, params.fraud)):
        weights = np.asarray(group.user_agent_weights, dtype=float)
        agent[mask] = rng.choice(USER_AGENTS, size=int(mask.sum()), p=weights / weights.sum())
    out["user_agent"] = agent

    attempts = np.where(
        fraud,
        rng.poisson(params.fraud.failed_attempts_mean, size=n),
        rng.poisson(params.legit.failed_attempts_mean, size=n),
    )
    out["failed_attempts"] = attempts.astype(np.int64)

    distance = np.zeros(n, dtype=np.int64)
    for mask, group in ((~fraud, params.legit), (fraud, params.fraud)):
        size = int(mask.sum())
        band = rng.choice(3, size=size, p=np.asarray(group.distance_probs) / sum(group.distance_probs))
        values = np.zeros(size, dtype=np.int64)
        values[band == 1] = rng.integers(750, 2000, size=int((band == 1).sum()))
        values[band == 2] = rng.integers(2067, 12000, size=int((band == 2).sum()))
        distance[mask] = values
    out["distance_to_billing"] = distance

    names = pd.concat([transactions["nameOrig"], transactions["nameDest"]], ignore_index=True)
    labels = np.concatenate([fraud, fraud])
    names_legit = pd.Index(names[~labels].unique())
    names_fraud = pd.Index(names[labels].unique())
    ages = _per_account(
        rng, names_legit, names_fraud,
        lambda size: _account_ages(rng, params.legit, size, params.max_account_age),
        lambda size: _account_ages(rng, params.fraud, size, params.max_account_age),
        "min",
    )
    out["orig_account_age"] = transactions["nameOrig"].map(ages).to_numpy(dtype=np.int64)
    out["dest_account_age"] = transactions["nameDest"].map(ages).to_numpy(dtype=np.int64)

    flags = _per_account(
        rng, names_legit, names_fraud,
        lambda size: rng.random(size) < params.legit.address_mismatch_rate,
        lambda size: rng.random(size) < params.fraud.address_mismatch_rate,
        "max",
    )
    out["address_mismatch"] = (
        transactions["nameOrig"].map(flags).to_numpy(dtype=bool)
        | transactions["nameDest"].map(flags).to_numpy(dtype=bool)
    ).astype(np.int64)
    return out[list(CONTEXT_COLUMNS)]


def apply_drift(transactions: pd.DataFrame, params: DriftParams, *, seed: int | None = None) -> pd.DataFrame:
    """Copy of ``transactions`` with regenerated context fields and scaled amounts."""
    drifted = transactions.copy()
    drifted[list(CONTEXT_COLUMNS)] = generate_context(transactions, params, seed=seed)
    if params.amount_scale != 1.0:
        for column in ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
            if column in drifted:
                drifted[column] = (drifted[column] * params.amount_scale).round(2)
    return drifted
