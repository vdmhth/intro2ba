

from pathlib import Path
import sys
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
)

# Project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fraud.features.transactions import build_features


# Input paths
DATA = Path(r"C:\Users\nguye\Downloads\full_data.parquet.gzip")
MODEL_PATH = ROOT / "models" / "model.joblib"
MODEL_JSON = ROOT / "models" / "model.json"

# Output directory
OUT = ROOT / "reports" / "evaluation"


def calculate_metrics(y, pred, amount):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    amount = np.asarray(amount, dtype=float)

    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())

    fraud_amount = amount[y == 1].sum()
    missed_amount = amount[(y == 1) & (pred == 0)].sum()

    return {
        "alerts": int(pred.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": (
            tp / (tp + fp) if tp + fp else 0.0
        ),
        "recall": (
            tp / (tp + fn) if tp + fn else 0.0
        ),
        "missed_fraud_amount": float(missed_amount),
        "missed_fraud_amount_fraction": (
            float(missed_amount / fraud_amount)
            if fraud_amount
            else 0.0
        ),
    }


def main():
    # Check required files.
    for path in [DATA, MODEL_PATH, MODEL_JSON]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    # Load model metadata.
    print("Loading model metadata...")

    meta = json.loads(
        MODEL_JSON.read_text(encoding="utf-8")
    )

    columns = meta["input_columns"]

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

    print("Loading dataset...")

    df = pd.read_parquet(
        DATA,
        columns=required,
        dtype_backend="pyarrow",
    )

    print("Dataset shape:", df.shape)

    # Keep chronological order.
    if not df["step"].is_monotonic_increasing:
        print("Sorting transactions by step...")

        df = df.sort_values(
            "step",
            kind="stable",
        ).reset_index(drop=True)
    else:
        print("Dataset is already sorted. Skipping sort.")

    # Reduce memory usage.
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

    for col in ["type", "nameDest", "user_agent"]:
        df[col] = df[col].astype("category")

    print(
        "DataFrame memory:",
        round(
            df.memory_usage(deep=True).sum() / 1024**3,
            3,
        ),
        "GB",
    )

    # Build recipient history across the full timeline first.
    print("Building features over the full transaction timeline...")

    features = build_features(
        df,
        include_context=True,
    )

    # Select Validation population.
    val_mask = (
        df["type"].isin(["TRANSFER", "CASH_OUT"])
        & (df["step"] > meta["train_end"])
        & (df["step"] <= meta["validation_end"])
    )

    X_val = features.loc[val_mask, columns]

    y_val = (
        df.loc[val_mask, "isFraud"]
        .astype(int)
        .to_numpy()
    )

    amount = (
        df.loc[val_mask, "amount"]
        .astype(float)
        .to_numpy()
    )

    if len(X_val) == 0:
        raise ValueError("Validation dataset is empty.")

    if y_val.sum() == 0:
        raise ValueError("Validation dataset contains no fraud cases.")

    print(
        f"Validation rows: {len(X_val):,}; "
        f"frauds: {int(y_val.sum()):,}"
    )

    # Load trained model.
    print("Loading trained model...")

    model = joblib.load(MODEL_PATH)

    print("Generating prediction scores...")

    scores = model.predict_proba(X_val)[:, 1]

    # Review threshold.
    # Preserve the existing Validation alert-budget rule.
    review_threshold = float(meta["threshold"])

    review_pred = (
        scores >= review_threshold
    ).astype(int)

    review_metrics = calculate_metrics(
        y_val,
        review_pred,
        amount,
    )

    # Block candidate:
    # Maximum recall among thresholds with >=90% precision.
    precision, recall, thresholds = precision_recall_curve(
        y_val,
        scores,
    )

    eligible = np.where(
        precision[:-1] >= 0.90
    )[0]

    block_threshold = None
    block_metrics = None

    if len(eligible) > 0:
        best_idx = eligible[
            np.argmax(recall[eligible])
        ]

        block_threshold = float(
            thresholds[best_idx]
        )

        block_pred = (
            scores >= block_threshold
        ).astype(int)

        block_metrics = calculate_metrics(
            y_val,
            block_pred,
            amount,
        )

    # Build threshold report.
    threshold_report = {
        "validation_average_precision": float(
            average_precision_score(y_val, scores)
        ),
        "review": {
            "threshold": review_threshold,
            **review_metrics,
        },
        "block_candidate": (
            {
                "minimum_precision_constraint": 0.90,
                "threshold": block_threshold,
                **block_metrics,
            }
            if block_metrics is not None
            else None
        ),
        "warning": (
            "Block threshold is a Validation candidate only. "
            "Do not enable automatic blocking without business approval."
        ),
    }

    # Create output directory.
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save threshold report.
    threshold_path = (
        OUT / "threshold_candidates_validation.json"
    )

    threshold_path.write_text(
        json.dumps(threshold_report, indent=2),
        encoding="utf-8",
    )

    print("Saved:", threshold_path)

    # Error analysis by transaction type.
    print("Analyzing errors by transaction type...")

    val = df.loc[
        val_mask,
        ["type", "amount"],
    ].copy()

    val["actual"] = y_val
    val["score"] = scores
    val["review_prediction"] = review_pred

    val["missed_fraud"] = (
        (val["actual"] == 1)
        & (val["review_prediction"] == 0)
    )

    val["missed_fraud_amount"] = np.where(
        val["missed_fraud"],
        val["amount"],
        0.0,
    )

    by_type = (
        val.groupby("type", observed=True)
        .agg(
            rows=("actual", "size"),
            frauds=("actual", "sum"),
            detected_frauds=("review_prediction", lambda x: int(
                ((val.loc[x.index, "actual"] == 1) & (x == 1)).sum()
            )),
            missed_frauds=("missed_fraud", "sum"),
            missed_fraud_amount=("missed_fraud_amount", "sum"),
            alerts=("review_prediction", "sum"),
        )
        .reset_index()
    )

    by_type["rows"] = by_type["rows"].astype(int)
    by_type["frauds"] = by_type["frauds"].astype(int)
    by_type["detected_frauds"] = by_type["detected_frauds"].astype(int)
    by_type["missed_frauds"] = by_type["missed_frauds"].astype(int)
    by_type["alerts"] = by_type["alerts"].astype(int)

    # Error analysis by transaction amount.
    print("Analyzing errors by transaction amount...")

    val["amount_band"] = pd.qcut(
        val["amount"],
        q=5,
        duplicates="drop",
    )

    by_amount = (
        val.groupby("amount_band", observed=True)
        .agg(
            rows=("actual", "size"),
            frauds=("actual", "sum"),
            detected_frauds=("review_prediction", lambda x: int(
                ((val.loc[x.index, "actual"] == 1) & (x == 1)).sum()
            )),
            missed_frauds=("missed_fraud", "sum"),
            missed_fraud_amount=("missed_fraud_amount", "sum"),
        )
        .reset_index()
    )

    by_amount["amount_band"] = by_amount[
        "amount_band"
    ].astype(str)

    for col in [
        "rows",
        "frauds",
        "detected_frauds",
        "missed_frauds",
    ]:
        by_amount[col] = by_amount[col].astype(int)

    # Save error analysis.
    type_path = OUT / "error_analysis_by_type.csv"
    amount_path = OUT / "error_analysis_by_amount.csv"

    by_type.to_csv(
        type_path,
        index=False,
    )

    by_amount.to_csv(
        amount_path,
        index=False,
    )

    print("Saved:", type_path)
    print("Saved:", amount_path)

    # Display final report.
    print("\nThreshold evaluation:")
    print(json.dumps(threshold_report, indent=2))

    print("\nError analysis by transaction type:")
    print(by_type.to_string(index=False))

    print("\nError analysis by transaction amount:")
    print(by_amount.to_string(index=False))

    print("\nEvaluation completed.")
    print("All outputs saved to:", OUT)


if __name__ == "__main__":
    main()
