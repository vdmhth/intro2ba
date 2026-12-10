
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)

# Project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fraud.features.transactions import build_features
from src.fraud.models.training import train_model


# Dataset location
DATA = Path(r"C:\Users\nguye\Downloads\full_data.parquet.gzip")

# Output location
OUT = ROOT / "reports" / "evaluation" / "imbalance_grid_validation.csv"


# Keep the selected CatBoost feature columns for a fair feature comparison.
FEATURES = [
    "amount_log",
    "type",
    "hour_sin",
    "hour_cos",
    "dest_prior_count",
    "dest_recv_24h",
    "user_agent",
    "orig_account_age",
    "dest_account_age",
    "address_mismatch",
    "failed_attempts",
    "distance_to_billing",
]


def evaluate(y, scores, amounts, budget=1000):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    amounts = np.asarray(amounts, dtype=float)

    if len(y) == 0:
        raise ValueError("Validation dataset is empty.")

    if len(y) != len(scores) or len(y) != len(amounts):
        raise ValueError("y, scores and amounts must have equal lengths.")

    if y.sum() == 0:
        raise ValueError("Validation dataset contains no fraud cases.")

    k = min(budget, len(scores))

    if k <= 0:
        raise ValueError("Alert budget must be greater than zero.")

    selected = np.argpartition(scores, -k)[-k:]

    pred = np.zeros(len(scores), dtype=int)
    pred[selected] = 1

    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())

    total_fraud_amount = amounts[y == 1].sum()
    missed_amount = amounts[(y == 1) & (pred == 0)].sum()

    return {
        "average_precision": float(
            average_precision_score(y, scores)
        ),
        "alerts": int(pred.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": float(
            precision_score(y, pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y, pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y, pred, zero_division=0)
        ),
        "missed_fraud_amount": float(missed_amount),
        "missed_fraud_amount_fraction": (
            float(missed_amount / total_fraud_amount)
            if total_fraud_amount
            else 0.0
        ),
        "threshold_at_budget": float(scores[selected].min()),
    }


def main():
    if not DATA.exists():
        raise FileNotFoundError(
            f"Cannot find dataset: {DATA}"
        )

    required = [
        "step",
        "type",
        "amount",
        "nameDest",
        "isFraud",
        "orig_account_age",
        "dest_account_age",
        "user_agent",
        "address_mismatch",
        "failed_attempts",
        "distance_to_billing",
    ]

    print("Loading data...")

    df = pd.read_parquet(
        DATA,
        columns=required,
        dtype_backend="pyarrow",
    )

    print("Dataset shape:", df.shape)

    # Keep chronological order.
    # Only sort if the source is not already sorted.
    if not df["step"].is_monotonic_increasing:
        print("Sorting transactions by step...")

        df = df.sort_values(
            "step",
            kind="stable",
        ).reset_index(drop=True)
    else:
        print("Dataset is already sorted. Skipping sort.")

    # Reduce memory usage without changing numeric values.
    for col in [
        "orig_account_age",
        "dest_account_age",
        "address_mismatch",
        "failed_attempts",
        "distance_to_billing",
        "step",
        "isFraud",
    ]:
        df[col] = pd.to_numeric(
            df[col],
            downcast="integer",
        )

    # Convert repeated string columns to categorical representation.
    for col in ["type", "nameDest", "user_agent"]:
        df[col] = df[col].astype("category")

    memory_gb = (
        df.memory_usage(deep=True).sum() / 1024**3
    )

    print(
        "DataFrame memory:",
        round(memory_gb, 3),
        "GB",
    )

    # Build recipient history across the full timeline first.
    print(
        "Building features over the full transaction timeline..."
    )

    features = build_features(
        df,
        include_context=True,
    )

    # Filter the modeling population AFTER feature construction.
    scope = df["type"].isin(["TRANSFER", "CASH_OUT"])

    train_mask = scope & (df["step"] <= 281)

    val_mask = (
        scope
        & (df["step"] > 281)
        & (df["step"] <= 335)
    )

    X_train = features.loc[train_mask, FEATURES]

    y_train = (
        df.loc[train_mask, "isFraud"]
        .astype(int)
    )

    X_val = features.loc[val_mask, FEATURES]

    y_val = (
        df.loc[val_mask, "isFraud"]
        .astype(int)
    )

    val_amounts = (
        df.loc[val_mask, "amount"]
        .astype(float)
        .to_numpy()
    )

    print(
        f"Train rows: {len(X_train):,}; "
        f"frauds: {y_train.sum():,}"
    )

    print(
        f"Validation rows: {len(X_val):,}; "
        f"frauds: {y_val.sum():,}"
    )

    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError(
            "Train or Validation dataset is empty."
        )

    strategies = [
        "none",
        "weight",
        "undersample",
        "smote",
    ]

    results = []

    for strategy in strategies:
        print(
            f"\nTraining LightGBM with imbalance={strategy}"
        )

        start = time.time()

        model = train_model(
            X_train,
            y_train,
            model="lightgbm",
            imbalance=strategy,
            sampling_strategy=0.1,
            random_state=42,
            model_params={
                "n_estimators": 150,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "n_jobs": 4,
            },
        )

        scores = model.predict_proba(X_val)[:, 1]

        metrics = evaluate(
            y_val,
            scores,
            val_amounts,
            budget=1000,
        )

        elapsed = time.time() - start

        result = {
            "model": "LightGBM",
            "imbalance": strategy,
            "sampling_strategy": (
                0.1
                if strategy in ["undersample", "smote"]
                else None
            ),
            "training_seconds": round(elapsed, 2),
            **metrics,
        }

        results.append(result)

        print(result)

        del model
        del scores

    # Save evaluation results.
    OUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUT,
        index=False,
    )

    print("\nEvaluation completed.")

    print(results_df.to_string(index=False))

    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
