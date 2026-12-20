"""Build the files the scoring service and monitoring need from the full timeline.

Outputs (all small enough for version control):
- models/recipient_history.npz        recipient history up to the snapshot step
- models/serving.json                  thresholds, scope and provenance for the API
- models/reference_train.parquet       training sample used as the data-drift reference
- models/reference_validation.parquet  validation sample with scores and labels
- tests/golden/golden_features.parquet engineered test rows with offline scores
- tests/golden/golden_stream.parquet   raw rows of the first stream step(s) with offline features and scores

Run from the repository root:
    python -m scripts.build_serving_artifacts --data data/interim/full_data.parquet.gzip
"""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.holdout_tabular import fixed_threshold_metrics
from src.fraud.features.online import RecipientHistory
from src.fraud.features.transactions import CONTEXT_FEATURES, build_features

SCOPE = ("TRANSFER", "CASH_OUT")
RAW_COLUMNS = ["step", "type", "amount", "nameOrig", "nameDest", "isFraud", *CONTEXT_FEATURES]
# Validation operating point at the 500-alert budget (reports/tabular_benchmark_catboost.json).
PRIORITY_THRESHOLD = 0.38772033263478123


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def transaction_ids(index) -> np.ndarray:
    return np.array([f"T{value:07d}" for value in index])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/interim/full_data.parquet.gzip"))
    parser.add_argument("--model", type=Path, default=Path("models/model.joblib"))
    parser.add_argument("--golden-stream-steps", type=int, default=1)
    parser.add_argument("--reference-rows", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    metadata = json.loads(args.model.with_suffix(".json").read_text(encoding="utf-8"))
    columns = metadata["input_columns"]
    train_end, val_end, test_end = metadata["train_end"], metadata["validation_end"], metadata["test_end"]
    stream_end = metadata["stream_end"]

    print("Reading", args.data, flush=True)
    transactions = pd.read_parquet(args.data, columns=RAW_COLUMNS, filters=[("step", "<=", stream_end)])
    transactions = transactions.reset_index(drop=True)
    transactions.insert(0, "transaction_id", transaction_ids(transactions.index))
    print("Building offline features for", len(transactions), "rows", flush=True)
    features = build_features(transactions, include_context=True)

    model = joblib.load(args.model)
    scope = transactions["type"].isin(SCOPE).to_numpy()
    scores = np.full(len(transactions), np.nan)
    scores[scope] = model.predict_proba(features.loc[scope, columns])[:, 1]

    step = transactions["step"]
    periods = {
        "validation": scope & step.between(train_end + 1, val_end).to_numpy(),
        "test": scope & step.between(val_end + 1, test_end).to_numpy(),
        "stream": scope & step.between(test_end + 1, stream_end).to_numpy(),
    }
    replay = {}
    for period, mask in periods.items():
        rows = transactions.loc[mask]
        replay[period] = fixed_threshold_metrics(rows["isFraud"], rows["amount"], scores[mask], metadata["threshold"])
        expected = metadata[period]
        for key in ("rows", "frauds", "alerts", "frauds_detected"):
            if replay[period][key] != expected[key]:
                raise RuntimeError(f"{period} {key}: {replay[period][key]} != model.json {expected[key]}")
        print(f"{period}: reproduced model.json ({replay[period]['alerts']} alerts, "
              f"{replay[period]['frauds_detected']}/{replay[period]['frauds']} frauds)", flush=True)

    models_dir = args.model.parent
    history = RecipientHistory.from_transactions(transactions.loc[step <= test_end])
    history.save(models_dir / "recipient_history.npz")
    print("Saved recipient history:", history.recipients, "recipients up to step", test_end, flush=True)

    rng = np.random.default_rng(args.seed)
    train_rows = np.flatnonzero(scope & (step <= train_end).to_numpy())
    sample = np.sort(rng.choice(train_rows, size=min(args.reference_rows, len(train_rows)), replace=False))
    reference = features.loc[sample, columns].assign(
        step=step.to_numpy()[sample], isFraud=transactions["isFraud"].to_numpy()[sample]
    )
    reference.to_parquet(models_dir / "reference_train.parquet", index=False)

    validation_rows = np.flatnonzero(periods["validation"])
    sample = np.sort(rng.choice(validation_rows, size=min(args.reference_rows, len(validation_rows)), replace=False))
    validation = features.loc[sample, columns].assign(
        step=step.to_numpy()[sample],
        amount=transactions["amount"].to_numpy()[sample],
        isFraud=transactions["isFraud"].to_numpy()[sample],
        score=scores[sample],
    )
    validation.to_parquet(models_dir / "reference_validation.parquet", index=False)

    golden_dir = Path("tests/golden")
    golden_dir.mkdir(parents=True, exist_ok=True)
    test_rows = np.flatnonzero(periods["test"])
    fraud_rows = test_rows[transactions["isFraud"].to_numpy()[test_rows] == 1]
    legit_rows = test_rows[transactions["isFraud"].to_numpy()[test_rows] == 0]
    chosen = np.sort(np.concatenate([
        rng.choice(fraud_rows, size=min(250, len(fraud_rows)), replace=False),
        rng.choice(legit_rows, size=750, replace=False),
    ]))
    golden_features = features.loc[chosen, columns].assign(
        transaction_id=transactions["transaction_id"].to_numpy()[chosen],
        isFraud=transactions["isFraud"].to_numpy()[chosen],
        expected_score=scores[chosen],
    )
    golden_features.to_parquet(golden_dir / "golden_features.parquet", index=False)

    first = test_end + 1
    stream_rows = step.between(first, first + args.golden_stream_steps - 1).to_numpy()
    golden_stream = transactions.loc[stream_rows].copy()
    golden_stream["expected_dest_prior_count"] = features.loc[stream_rows, "dest_prior_count"]
    golden_stream["expected_dest_recv_24h"] = features.loc[stream_rows, "dest_recv_24h"]
    golden_stream["expected_score"] = scores[stream_rows]
    golden_stream.to_parquet(golden_dir / "golden_stream.parquet", index=False)
    print("Golden sets:", len(golden_features), "engineered rows,", len(golden_stream),
          "raw stream rows", flush=True)

    serving = {
        "model_file": args.model.name,
        "model_metadata": args.model.with_suffix(".json").name,
        "model": metadata["model"],
        "model_version": f"{metadata['model']}-{metadata['version']}-{sha256(args.model)[:12]}",
        "model_sha256_prefix": sha256(args.model)[:12],
        "scope": list(SCOPE),
        "input_columns": columns,
        "thresholds": {
            "review": metadata["threshold"],
            "priority_review": PRIORITY_THRESHOLD,
        },
        "threshold_source": {
            "review": "Validation cutoff at the 1,000-alert budget (models/model.json)",
            "priority_review": "Validation cutoff at the 500-alert budget (reports/tabular_benchmark_catboost.json)",
        },
        "history_file": "recipient_history.npz",
        "history_snapshot_step": test_end,
        "periods": {"train_end": train_end, "validation_end": val_end, "test_end": test_end, "stream_end": stream_end},
        "data_file": args.data.name,
        "data_sha256": sha256(args.data),
        "offline_replay": replay,
    }
    (models_dir / "serving.json").write_text(json.dumps(serving, indent=2) + "\n", encoding="utf-8")
    print("Wrote", models_dir / "serving.json")


if __name__ == "__main__":
    main()
