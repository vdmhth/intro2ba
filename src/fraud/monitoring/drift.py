"""Population stability index (PSI) for data and prediction drift."""

from __future__ import annotations

import numpy as np
import pandas as pd

PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25


def _bucket_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    values = reference[~np.isnan(reference)]
    if not len(values):
        return np.array([])
    return np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]))


def _shares(values: pd.Series, *, categorical: bool, edges=None, categories=None) -> pd.Series:
    if categorical:
        labels = values.astype("string").fillna("__missing__")
        return labels.value_counts(normalize=True).reindex(categories, fill_value=0.0)
    numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    buckets = np.where(np.isnan(numbers), -1, np.searchsorted(edges, numbers, side="right"))
    counts = pd.Series(buckets).value_counts(normalize=True)
    return counts.reindex(range(-1, len(edges) + 1), fill_value=0.0)


def psi(reference: pd.Series, current: pd.Series, *, categorical: bool = False,
        bins: int = 10, epsilon: float = 1e-4) -> float:
    """PSI = sum((q - p) * ln(q / p)) over reference-quantile bins or categories."""
    if not len(current) or not len(reference):
        return float("nan")
    if categorical:
        categories = sorted(set(reference.astype("string").fillna("__missing__"))
                            | set(current.astype("string").fillna("__missing__")))
        p = _shares(reference, categorical=True, categories=categories)
        q = _shares(current, categorical=True, categories=categories)
    else:
        edges = _bucket_edges(pd.to_numeric(reference, errors="coerce").to_numpy(dtype=float), bins)
        p = _shares(reference, categorical=False, edges=edges)
        q = _shares(current, categorical=False, edges=edges)
    p = np.clip(p.to_numpy(), epsilon, None)
    q = np.clip(q.to_numpy(), epsilon, None)
    return float(np.sum((q - p) * np.log(q / p)))


def psi_table(reference: pd.DataFrame, current: pd.DataFrame, columns, categorical=()) -> dict[str, float]:
    return {column: psi(reference[column], current[column], categorical=column in categorical)
            for column in columns}


def psi_level(value: float) -> str:
    if np.isnan(value):
        return "n/a"
    if value >= PSI_SIGNIFICANT:
        return "significant"
    if value >= PSI_MODERATE:
        return "moderate"
    return "stable"
