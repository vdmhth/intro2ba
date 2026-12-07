"""Evaluate transparent rule baselines on the chronological validation period.

The amount cutoff is the approximately 634,000 outlier boundary described in
docs/feature_spec_da.md. It is an exploratory heuristic, not an approved
operating policy. This script does not train or tune a model.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from src.fraud.evaluation.metrics import binary_metrics, cost_metrics

DEFAULT_AMOUNT_CUTOFF = 634000.0


def build_rule_predictions(
    transactions: pd.DataFrame,
    amount_cutoff: float = DEFAULT_AMOUNT_CUTOFF,
) -> dict[str, np.ndarray]:
    required = {"amount", "isFlaggedFraud"}
    missing = required.difference(transactions.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if not np.isfinite(amount_cutoff) or amount_cutoff < 0:
        raise ValueError("amount_cutoff must be finite and nonnegative")

    flagged = pd.to_numeric(
        transactions["isFlaggedFraud"], errors="coerce"
    ).fillna(0)
    if not set(flagged.unique()).issubset({0, 1}):
        raise ValueError("isFlaggedFraud must contain only binary values")

    amount = pd.to_numeric(transactions["amount"], errors="coerce")
    if amount.isna().any() or not np.isfinite(amount.to_numpy(dtype=float)).all():
        raise ValueError("amount must contain finite numeric values")

    flagged_values = flagged.astype(int).to_numpy()
    high_amount = (amount.to_numpy(dtype=float) > amount_cutoff).astype(int)
    return {
        "isFlaggedFraud": flagged_values,
        "amount_above_eda_cutoff": high_amount,
        "isFlaggedFraud_or_amount_above_cutoff": np.maximum(
            flagged_values, high_amount
        ),
    }


def evaluate_rule_baselines(
    transactions: pd.DataFrame,
    *,
    amount_cutoff: float = DEFAULT_AMOUNT_CUTOFF,
    review_cost_per_fp: float | None = None,
    loss_fraction: float | None = None,
) -> list[dict]:
    required = {"isFraud", "amount"}
    missing = required.difference(transactions.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    labels = pd.to_numeric(transactions["isFraud"], errors="coerce")
    if (
        labels.isna().any()
        or not set(labels.unique()).issubset({0, 1})
        or labels.nunique() != 2
    ):
        raise ValueError("Validation period must contain both binary isFraud labels")

    amounts = pd.to_numeric(transactions["amount"], errors="coerce")
    if amounts.isna().any() or not np.isfinite(amounts.to_numpy(dtype=float)).all():
        raise ValueError("amount must contain finite numeric values")

    if (review_cost_per_fp is None) != (loss_fraction is None):
        raise ValueError("Provide both cost assumptions, or neither")
    if review_cost_per_fp is not None and (
        not np.isfinite(review_cost_per_fp) or review_cost_per_fp < 0
    ):
        raise ValueError("review_cost_per_fp must be finite and nonnegative")
    if loss_fraction is not None and (
        not np.isfinite(loss_fraction) or not 0 <= loss_fraction <= 1
    ):
        raise ValueError("loss_fraction must be between 0 and 1")

    y_true = labels.astype(int).tolist()
    amount_values = amounts.astype(float).tolist()
    rows = []
    for rule_name, y_pred in build_rule_predictions(
        transactions, amount_cutoff
    ).items():
        metrics = binary_metrics(
            y_true, y_pred.tolist(), amounts=amount_values
        )
        costs = cost_metrics(
            false_positives=metrics["fp"],
            missed_fraud_amount=metrics["missed_fraud_amount"],
            review_cost_per_fp=review_cost_per_fp,
            loss_fraction=loss_fraction,
        )
        rows.append({
            "rule": rule_name,
            **metrics,
            "false_positive_review_cost": costs["false_positive_review_cost"],
            "false_negative_loss_cost": costs["false_negative_loss_cost"],
            "total_cost": costs["total_cost"],
            "review_cost_per_fp": review_cost_per_fp,
            "loss_fraction": loss_fraction,
            "amount_cutoff": amount_cutoff,
        })
    return rows


def read_transactions(path: Path) -> pd.DataFrame:
    required_columns = [
        "step",
        "type",
        "amount",
        "isFraud",
        "isFlaggedFraud",
    ]

    name = path.name.lower()

    if name.endswith(".csv") or name.endswith(".csv.gz"):
        return pd.read_csv(path, usecols=required_columns)

    return pd.read_parquet(path, columns=required_columns)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="Full timeline CSV or Parquet file")
    parser.add_argument("--train-end", type=int, default=281)
    parser.add_argument("--val-end", type=int, default=335)
    parser.add_argument("--scope", choices=("all", "transfer_cash_out"),
                        default="transfer_cash_out")
    parser.add_argument("--amount-cutoff", type=float,
                        default=DEFAULT_AMOUNT_CUTOFF)
    parser.add_argument("--review-cost-per-fp", type=float)
    parser.add_argument("--loss-fraction", type=float)
    parser.add_argument("--out", type=Path,
                        default=Path("reports/evaluation/rule_baselines_validation.csv"))
    args = parser.parse_args()

    if not 0 <= args.train_end < args.val_end:
        parser.error("Expected 0 <= train-end < val-end")
    if (args.review_cost_per_fp is None) != (args.loss_fraction is None):
        parser.error("Provide both cost assumptions or neither")

    transactions = read_transactions(args.data)
    required = {"step", "type", "isFraud", "amount", "isFlaggedFraud"}
    missing = required.difference(transactions.columns)
    if missing:
        parser.error(f"Data is missing required columns: {', '.join(sorted(missing))}")

    validation = transactions.loc[
        (transactions["step"] > args.train_end)
        & (transactions["step"] <= args.val_end)
    ].copy()
    if args.scope == "transfer_cash_out":
        validation = validation.loc[
            validation["type"].isin(("TRANSFER", "CASH_OUT"))
        ]
    if validation.empty:
        parser.error("No rows found in the requested validation period and scope")

    rows = evaluate_rule_baselines(
        validation,
        amount_cutoff=args.amount_cutoff,
        review_cost_per_fp=args.review_cost_per_fp,
        loss_fraction=args.loss_fraction,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"Validation rows: {len(validation):,}; "
        f"frauds: {int(validation['isFraud'].sum()):,}"
    )
    print(f"Rule baseline report written to: {args.out.resolve()}")


if __name__ == "__main__":
    main()
