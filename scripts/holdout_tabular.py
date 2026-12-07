"""Evaluate validation-selected CatBoost and TabICLv2 on later PaySim periods."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from scripts.benchmark_tabular import fit_tabicl
from src.fraud.features.transactions import CONTEXT_FEATURES, build_features
from src.fraud.models.catboost import fit_catboost


def fixed_threshold_metrics(labels, amounts, scores, threshold):
    fraud = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores)
    if len(scores) != len(fraud) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per transaction")
    alerts = scores >= threshold
    caught = int((fraud & alerts).sum())
    frauds = int(fraud.sum())
    missed = float(np.asarray(amounts)[fraud & ~alerts].sum())
    total_amount = float(np.asarray(amounts)[fraud].sum())
    return {
        "rows": len(fraud),
        "frauds": frauds,
        "average_precision": float(average_precision_score(fraud, scores)),
        "alerts": int(alerts.sum()),
        "alert_rate": float(alerts.mean()),
        "frauds_detected": caught,
        "false_alerts": int(alerts.sum()) - caught,
        "precision": caught / int(alerts.sum()) if alerts.any() else 0.0,
        "recall": caught / frauds if frauds else 0.0,
        "missed_fraud_amount": missed,
        "missed_fraud_amount_fraction": missed / total_amount if total_amount else None,
    }


def write_json(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def export_catboost(path, pipeline, sample, entry, report):
    with NamedTemporaryFile(dir=path.parent) as temporary:
        joblib.dump(pipeline, temporary, compress=3)
        temporary.flush()
        temporary.seek(0)
        restored = joblib.load(temporary)
        np.testing.assert_array_equal(restored.predict_proba(sample), pipeline.predict_proba(sample))
        os.link(temporary.name, path)
    write_json(path.with_suffix(".json"), {
        "model": report["model"],
        "version": report["version"],
        "scope": report["scope"],
        "input_columns": entry["features"],
        "threshold": entry["threshold"],
        "settings": entry["settings"],
        "train_end": report["train_end"],
        "validation_end": report["val_end"],
        "test_end": report["test_end"],
        "stream_end": report["stream_end"],
        "selected_on": report["benchmark_report"],
        "validation": entry["validation"],
        "test": entry["test"],
        "stream": entry["stream"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("catboost", "tabicl"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/interim/full_data.parquet.gzip"))
    parser.add_argument("--test-end", type=int, default=399)
    parser.add_argument("--stream-end", type=int, default=743)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path(".venv/tabicl-classifier-v2-20260212.ckpt")
    )
    args = parser.parse_args()
    paths = [args.output]
    if args.export:
        if args.model != "catboost" or args.export.suffix != ".joblib":
            parser.error("Export requires CatBoost and a .joblib path")
        paths.extend((args.export, args.export.with_suffix(".json")))
    if len(paths) != len(set(paths)) or any(path.exists() for path in paths):
        parser.error("Use distinct new paths for evaluation and export outputs")

    benchmark_path = Path(f"reports/tabular_benchmark_{args.model}.json")
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    train_end, val_end = benchmark["train_end"], benchmark["val_end"]
    if not train_end < val_end < args.test_end < args.stream_end:
        parser.error("Expected train end < validation end < test end < stream end")
    if benchmark["scope"] != "transfer_cash_out":
        parser.error("Holdout comparison expects the TRANSFER/CASH_OUT benchmark")

    feature_sets = ("full", "base") if args.model == "catboost" else ("base",)
    include_context = "full" in feature_sets
    raw_columns = ["step", "nameDest", "type", "amount", "isFraud"]
    if include_context:
        raw_columns.extend(CONTEXT_FEATURES)
    transactions = pd.read_parquet(
        args.data, columns=raw_columns, filters=[("step", "<=", args.stream_end)]
    )
    features = build_features(transactions, include_context=include_context)
    eligible = transactions["type"].isin(("TRANSFER", "CASH_OUT"))
    train = transactions["step"] <= train_end
    train &= eligible
    evaluation = (transactions["step"] > train_end) & eligible
    evaluation_data = transactions.loc[evaluation]
    step = evaluation_data["step"]
    periods = {
        "validation": step <= val_end,
        "test": step.between(val_end + 1, args.test_end),
        "stream": step > args.test_end,
    }
    report = {
        "model": args.model,
        "version": benchmark["version"],
        "benchmark_report": str(benchmark_path),
        "scope": benchmark["scope"],
        "train_end": train_end,
        "val_end": val_end,
        "test_end": args.test_end,
        "stream_end": args.stream_end,
        "selection_alert_budget_on_validation": 1000,
        "results": [],
    }
    export = None
    for feature_set in feature_sets:
        candidates = (row for row in benchmark["results"] if row["feature_set"] == feature_set)
        selected = max(candidates, key=lambda row: (
            row["by_alert_budget"]["1000"]["frauds_detected"],
            -row["by_alert_budget"]["1000"]["missed_fraud_amount_fraction"],
        ))
        settings = selected["settings"]
        columns = selected["features"]
        reference = selected["by_alert_budget"]["1000"]
        threshold = reference["threshold"]
        x_train = features.loc[train, columns]
        y_train = transactions.loc[train, "isFraud"]
        x_eval = features.loc[evaluation, columns]
        print(f"Evaluating {args.model} {feature_set} with validation threshold {threshold:.8f}", flush=True)
        if args.model == "catboost":
            model = fit_catboost(x_train, y_train, settings=settings, threads=args.threads)
            scores = model.predict_proba(x_eval)[:, 1]
        else:
            args.context_sizes = (settings["context_rows"],)
            args.icl_estimators = settings["n_estimators"]
            args.device = settings["device"]
            args.query_batch_size = 2048
            _, scores, _ = next(fit_tabicl(args, x_train, y_train, x_eval))

        entry = {
            "feature_set": feature_set, "features": columns,
            "settings": settings, "threshold": threshold,
        }
        for period, mask in periods.items():
            rows = evaluation_data.loc[mask]
            entry[period] = fixed_threshold_metrics(
                rows["isFraud"], rows["amount"], scores[mask.to_numpy()], threshold
            )
            metrics = entry[period]
            print(f"{period}: {metrics['frauds_detected']}/{metrics['frauds']} frauds, "
                  f"{metrics['alerts']} alerts", flush=True)
        for key in ("alerts", "frauds_detected"):
            if entry["validation"][key] != reference[key]:
                raise RuntimeError(f"Validation replay changed {feature_set} {key}")
        report["results"].append(entry)
        if args.export and feature_set == "full":
            export = (model, x_eval.iloc[:32], entry)

    if export is not None:
        model, sample, entry = export
        export_catboost(args.export, model, sample, entry, report)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
