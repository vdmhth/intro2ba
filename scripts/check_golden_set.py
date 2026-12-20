"""Compare API scores with the offline pipeline on the golden sets. Run before any replay.

Two checks:
1. Model parity: engineered test rows -> POST /predict/features -> offline scores.
2. End-to-end parity: the raw rows of the first stream step -> POST /predict after
   resetting history -> offline recipient-history features and scores.

The check passes when every score is within --tolerance of the offline score and
every alert decision is the same. History is reset again afterwards.

    python -m scripts.check_golden_set --api-url http://localhost:8000
    python -m scripts.check_golden_set --in-process
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.replay_stream import SEND_COLUMNS, HttpClient, InProcessClient, to_records

GOLDEN_DIR = Path("tests/golden")


def chunks(frame, size):
    for start in range(0, len(frame), size):
        yield frame.iloc[start : start + size]


def compare(expected, actual, tolerance, threshold, label):
    expected, actual = np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)
    difference = np.abs(expected - actual)
    decision_mismatch = int(((expected >= threshold) != (actual >= threshold)).sum())
    result = {
        "rows": int(len(expected)),
        "max_abs_difference": float(difference.max()) if len(difference) else 0.0,
        "rows_above_tolerance": int((difference > tolerance).sum()),
        "alert_decision_mismatches": decision_mismatch,
        "passed": bool((difference <= tolerance).all() and decision_mismatch == 0),
    }
    print(f"{label}: {result}")
    return result


def measure_latency(client, stream: pd.DataFrame, *, single_runs: int = 15) -> dict:
    """Measure single-transaction what-if latency (server + round-trip)."""
    sample = stream[stream["type"].isin(["TRANSFER", "CASH_OUT"])].head(single_runs)
    records = to_records(sample[SEND_COLUMNS])
    server_ms, round_trip_ms = [], []
    for record in records:
        started = time.perf_counter()
        response = client.predict({"transactions": [record], "update_history": False, "explain": True})
        round_trip_ms.append((time.perf_counter() - started) * 1000)
        server_ms.append(float(response["latency_ms"]))
    return {
        "single_runs": len(records),
        "single_server_ms_p50": round(float(np.median(server_ms)), 2),
        "single_server_ms_p95": round(float(np.percentile(server_ms, 95)), 2),
        "single_round_trip_ms_p50": round(float(np.median(round_trip_ms)), 2),
        "single_round_trip_ms_p95": round(float(np.percentile(round_trip_ms, 95)), 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api-url", default=os.environ.get("API_URL", "http://localhost:8000"))
    parser.add_argument("--in-process", action="store_true")
    parser.add_argument("--admin-token", default=os.environ.get("ADMIN_TOKEN"))
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--benchmark", action="store_true", help="Record single-request and batch latency metrics")
    parser.add_argument("--output", type=Path, default=Path("reports/monitoring/golden_set_check.json"))
    args = parser.parse_args()

    client = InProcessClient() if args.in_process else HttpClient(args.api_url, args.admin_token)
    model = client.model()
    threshold = model["thresholds"]["review"]

    golden = pd.read_parquet(GOLDEN_DIR / "golden_features.parquet")
    scores = []
    for part in chunks(golden[model["input_columns"]], 1000):
        response = client.predict_features({"rows": to_records(part)})
        scores.extend(response["scores"])
    model_check = compare(golden["expected_score"], scores, args.tolerance, threshold, "Model parity")

    stream = pd.read_parquet(GOLDEN_DIR / "golden_stream.parquet")
    client.reset()
    predictions, batch_server_ms, batch_round_trip_ms = [], [], []
    for part in chunks(stream[SEND_COLUMNS], 2000):
        started = time.perf_counter()
        response = client.predict(
            {"transactions": to_records(part), "update_history": True, "return_features": True}
        )
        batch_round_trip_ms.append((time.perf_counter() - started) * 1000)
        batch_server_ms.append(float(response["latency_ms"]))
        predictions.extend(response["predictions"])
    client.reset()

    result = pd.json_normalize(predictions, max_level=1)
    scoped = result["in_scope"].to_numpy()
    expected_scope = stream["expected_score"].notna().to_numpy()
    history = {}
    for column in ("dest_prior_count", "dest_recv_24h"):
        mismatches = int(
            (
                result.loc[scoped, f"features.{column}"].to_numpy()
                != stream.loc[scoped, f"expected_{column}"].to_numpy()
            ).sum()
        )
        history[column] = mismatches
    end_to_end = compare(
        stream.loc[scoped, "expected_score"],
        result.loc[scoped, "score"],
        args.tolerance,
        threshold,
        "End-to-end parity",
    )
    end_to_end["scope_mismatches"] = int((scoped != expected_scope).sum())
    end_to_end["history_feature_mismatches"] = history
    end_to_end["passed"] = bool(
        end_to_end["passed"] and end_to_end["scope_mismatches"] == 0 and not any(history.values())
    )
    end_to_end["raw_rows_sent"] = int(len(stream))
    end_to_end["frauds_in_scope"] = int(stream.loc[scoped, "isFraud"].sum())

    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": "in-process" if args.in_process else args.api_url,
        "model_version": model["model_version"],
        "tolerance": args.tolerance,
        "review_threshold": threshold,
        "model_parity": model_check,
        "end_to_end_parity": end_to_end,
        "passed": model_check["passed"] and end_to_end["passed"],
    }
    if args.benchmark:
        latency = measure_latency(client, stream)
        latency.update(
            {
                "batch_size": 2000,
                "batch_server_ms_p50": round(float(np.median(batch_server_ms)), 2),
                "batch_round_trip_ms_p50": round(float(np.median(batch_round_trip_ms)), 2),
                "batch_ms_per_transaction": round(float(sum(batch_server_ms) / len(stream)), 4),
            }
        )
        report["latency"] = latency
        print("Latency:", latency)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("PASSED" if report["passed"] else "FAILED", "->", args.output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
