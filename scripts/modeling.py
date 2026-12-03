"""Tune on a chronological validation set or export a locked model."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, precision_score, recall_score

from src.fraud.features.transactions import (
    AMOUNT_HISTORY_FEATURES,
    CONTEXT_FEATURES,
    FEATURE_SETS,
    build_features,
)
from src.fraud.models.training import train_model


MODEL_GRID = {
    "logistic": [{"C": 0.1}, {"C": 1.0}],
    "random_forest": [
        {"n_estimators": 100, "max_depth": depth, "min_samples_leaf": 10, "n_jobs": 4}
        for depth in (8, 14)
    ],
    "lightgbm": [
        {"n_estimators": 150, "learning_rate": 0.05, "num_leaves": leaves, "n_jobs": 4}
        for leaves in (15, 31)
    ],
}


def score_model(pipeline, features, transactions, threshold, false_alert_cost, loss_fraction):
    labels = transactions["isFraud"]
    if set(labels.unique()) != {0, 1}:
        raise ValueError("Evaluation period must contain both binary labels")
    probabilities = pipeline.predict_proba(features)[:, 1]
    alerts = probabilities >= threshold
    metrics = {
        "rows": len(labels),
        "frauds": int(labels.sum()),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "precision": float(precision_score(labels, alerts, zero_division=0)),
        "recall": float(recall_score(labels, alerts, zero_division=0)),
        "false_alerts": int(((labels == 0) & alerts).sum()),
        "missed_frauds": int(((labels == 1) & ~alerts).sum()),
    }
    if false_alert_cost is not None:
        missed_amounts = transactions.loc[(labels == 1) & ~alerts, "amount"]
        if not np.isfinite(missed_amounts.to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError("Cost evaluation requires finite amounts for missed frauds")
        metrics["cost"] = float(
            false_alert_cost * metrics["false_alerts"] + loss_fraction * missed_amounts.sum()
        )
    return metrics


def run_candidate(config, features, transactions, train_rows, eval_rows, args):
    allowed_features = FEATURE_SETS[config["feature_set"]]
    columns = config.get("features", list(allowed_features))
    if not columns or not set(columns).issubset(allowed_features):
        raise ValueError("Selected features must belong to the configured feature set")
    pipeline = train_model(
        features.loc[train_rows, columns],
        transactions.loc[train_rows, "isFraud"],
        model=config["model"],
        imbalance=config["imbalance"],
        model_params=config.get("model_params"),
        sampling_strategy=config.get("sampling_strategy", "auto"),
    )
    metrics = score_model(
        pipeline,
        features.loc[eval_rows, columns],
        transactions.loc[eval_rows],
        config["threshold"],
        args.false_alert_cost,
        args.loss_fraction,
    )
    return pipeline, metrics


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, required=True, help="Full timeline CSV or Parquet")
    common.add_argument("--train-end", type=int, required=True)
    common.add_argument("--val-end", type=int, required=True)
    common.add_argument("--scope", required=True, choices=("all", "transfer_cash_out"))
    common.add_argument("--output", type=Path, required=True)
    common.add_argument("--false-alert-cost", type=float)
    common.add_argument("--loss-fraction", type=float, default=1.0)
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    tune = actions.add_parser("tune", parents=[common])
    tune.add_argument(
        "--feature-sets",
        nargs="+",
        choices=FEATURE_SETS,
        default=("base", "base_no_history", "full"),
    )
    tune.add_argument("--models", nargs="+", choices=MODEL_GRID, default=list(MODEL_GRID))
    tune.add_argument(
        "--imbalance", choices=("none", "weight", "undersample", "smote"), default="weight"
    )
    tune.add_argument("--sampling-ratio", type=float, default=0.1)
    tune.add_argument("--threshold", type=float, default=0.5)
    tune.add_argument(
        "--drop-features", nargs="+", choices=FEATURE_SETS["full_amount_history"], default=[]
    )
    tune.add_argument("--importance-repeats", type=int, default=0)
    finalize = actions.add_parser("finalize", parents=[common])
    finalize.add_argument("--test-end", type=int, required=True)
    finalize.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    if not 0 <= args.train_end < args.val_end:
        parser.error("Expected 0 <= train-end < val-end")
    if not 0 <= args.loss_fraction <= 1 or (
        args.false_alert_cost is not None
        and (not np.isfinite(args.false_alert_cost) or args.false_alert_cost < 0)
    ):
        parser.error("Expected loss fraction in [0, 1] and a finite, nonnegative alert cost")

    if args.action == "tune":
        if not 0 < args.sampling_ratio <= 1 or not 0 <= args.threshold <= 1:
            parser.error("Expected sampling ratio in (0, 1] and threshold in [0, 1]")
        if args.importance_repeats < 0:
            parser.error("Expected a nonnegative number of importance repeats")
        feature_sets = args.feature_sets
        end_step = args.val_end
        metadata_path = args.output
    else:
        if args.val_end >= args.test_end:
            parser.error("Expected val-end < test-end")
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if not 0 <= config["threshold"] <= 1:
            parser.error("Expected threshold in [0, 1]")
        feature_sets = [config["feature_set"]]
        end_step = args.test_end
        metadata_path = args.output.with_suffix(".json")
        if args.output.suffix != ".joblib":
            parser.error("Final output must have a .joblib extension")
    if args.output.exists() or metadata_path.exists():
        parser.error("Output already exists. Choose a new output path.")

    if args.data.name.endswith((".csv", ".csv.gz", ".zip")):
        transactions = pd.read_csv(args.data)
    else:
        transactions = pd.read_parquet(args.data)
    transactions = transactions.loc[transactions["step"] <= end_step].reset_index(drop=True)
    used_columns = {column for name in feature_sets for column in FEATURE_SETS[name]}
    features = build_features(
        transactions,
        include_context=bool(used_columns.intersection(CONTEXT_FEATURES)),
        include_amount_history=bool(used_columns.intersection(AMOUNT_HISTORY_FEATURES)),
    )
    eligible = pd.Series(True, index=transactions.index)
    if args.scope == "transfer_cash_out":
        eligible = transactions["type"].isin(("TRANSFER", "CASH_OUT"))
    train_rows = eligible & (transactions["step"] <= args.train_end)
    metadata = {
        "train_end": args.train_end,
        "val_end": args.val_end,
        "scope": args.scope,
        "false_alert_cost": args.false_alert_cost,
        "loss_fraction": args.loss_fraction,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.action == "tune":
        eval_rows = eligible & (transactions["step"] > args.train_end)
        results = []
        best_pipeline = None
        best_precision = -1.0
        for feature_set in feature_sets:
            for model in args.models:
                for model_params in MODEL_GRID[model]:
                    config = {
                        "feature_set": feature_set,
                        "model": model,
                        "model_params": model_params,
                        "imbalance": args.imbalance,
                        "sampling_strategy": args.sampling_ratio,
                        "threshold": args.threshold,
                    }
                    if args.drop_features:
                        config["features"] = [
                            name for name in FEATURE_SETS[feature_set]
                            if name not in args.drop_features
                        ]
                    pipeline, metrics = run_candidate(
                        config, features, transactions, train_rows, eval_rows, args
                    )
                    results.append({"config": config, "validation": metrics})
                    if args.importance_repeats and metrics["average_precision"] > best_precision:
                        best_pipeline = pipeline
                        best_precision = metrics["average_precision"]
        results.sort(key=lambda result: result["validation"]["average_precision"], reverse=True)
        metadata["results"] = results
        if best_pipeline is not None:
            columns = list(best_pipeline.feature_names_in_)
            validation = features.loc[eval_rows, columns]
            validation = validation.sample(n=min(40_000, len(validation)), random_state=42)
            labels = transactions.loc[validation.index, "isFraud"]
            if labels.nunique() != 2:
                raise ValueError("The permutation importance sample must contain both classes")
            importance = permutation_importance(
                best_pipeline,
                validation,
                labels,
                scoring="average_precision",
                n_repeats=args.importance_repeats,
                random_state=42,
            )
            metadata["permutation_importance"] = {
                "config": results[0]["config"],
                "rows": len(validation),
                "average_precision_drop": dict(zip(columns, importance.importances_mean)),
            }
    else:
        eval_rows = eligible & (transactions["step"] > args.val_end)
        pipeline, metrics = run_candidate(config, features, transactions, train_rows, eval_rows, args)
        metadata.update(
            config=config,
            test_end=args.test_end,
            input_columns=list(pipeline.feature_names_in_),
            test=metrics,
        )
        with args.output.open("xb") as handle:
            joblib.dump(pipeline, handle)
    with metadata_path.open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
