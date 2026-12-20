"""Replay a stream file against the scoring API in chronological batches and log the results.

Labels never leave the client: the API receives only the fields available at
scoring time. The log joins the API response with the labels afterwards, which
is how delayed fraud labels (chargebacks, analyst outcomes) reach monitoring.

Examples, from the repository root:
    # API running locally (uvicorn app.api.main:app --port 8000)
    python -m scripts.replay_stream --stream data/stream/stream_drift.parquet --reset

    # Deployed API
    python -m scripts.replay_stream --api-url https://<space>.hf.space --reset --admin-token $ADMIN_TOKEN

    # Without HTTP, loading the same scoring code in-process
    python -m scripts.replay_stream --stream data/stream/stream_drift.parquet --in-process
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SEND_COLUMNS = [
    "transaction_id", "step", "type", "amount", "nameOrig", "nameDest", "user_agent",
    "orig_account_age", "dest_account_age", "address_mismatch", "failed_attempts", "distance_to_billing",
]
LABEL_COLUMNS = ["transaction_id", "isFraud", "phase", "scenario", "nameOrig", "nameDest"]


class HttpClient:
    def __init__(self, url: str, admin_token: str | None, timeout: float = 120.0):
        import requests

        self.url = url.rstrip("/")
        self.session = requests.Session()
        self.timeout = timeout
        if admin_token:
            self.session.headers["X-Admin-Token"] = admin_token

    def _call(self, method, path, **kwargs):
        for attempt in range(4):
            try:
                response = self.session.request(method, self.url + path, timeout=self.timeout, **kwargs)
                if response.status_code >= 500 and attempt < 3:
                    raise RuntimeError(f"{response.status_code}: {response.text[:200]}")
                response.raise_for_status()
                return response.json()
            except Exception as error:  # cold starts on free tiers can drop the first requests
                if attempt == 3:
                    raise
                wait = 5 * (attempt + 1)
                print(f"  {path} failed ({error}); retrying in {wait}s", flush=True)
                time.sleep(wait)

    def health(self):
        return self._call("GET", "/health")

    def model(self):
        return self._call("GET", "/model")

    def reset(self):
        return self._call("POST", "/admin/reset")

    def predict(self, payload):
        return self._call("POST", "/predict", json=payload)

    def predict_features(self, payload):
        return self._call("POST", "/predict/features", json=payload)


class InProcessClient:
    """Calls the FastAPI app through its test client, so the HTTP contract is still exercised."""

    def __init__(self):
        from fastapi.testclient import TestClient

        from app.api.main import app

        self.client = TestClient(app)
        self.client.__enter__()

    def _check(self, response):
        response.raise_for_status()
        return response.json()

    def health(self):
        return self._check(self.client.get("/health"))

    def model(self):
        return self._check(self.client.get("/model"))

    def reset(self):
        return self._check(self.client.post("/admin/reset", headers={"X-Admin-Token": os.environ.get("ADMIN_TOKEN", "")}))

    def predict(self, payload):
        return self._check(self.client.post("/predict", json=payload))

    def predict_features(self, payload):
        return self._check(self.client.post("/predict/features", json=payload))


def to_records(frame: pd.DataFrame) -> list[dict]:
    frame = frame.astype(object).where(frame.notna(), None)
    records = frame.to_dict("records")
    for record in records:
        for key, value in record.items():
            if isinstance(value, np.generic):
                record[key] = value.item()
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stream", type=Path, default=Path("data/stream/stream_drift.parquet"))
    parser.add_argument("--api-url", default=os.environ.get("API_URL", "http://localhost:8000"))
    parser.add_argument("--in-process", action="store_true", help="Score through the app without a server")
    parser.add_argument("--admin-token", default=os.environ.get("ADMIN_TOKEN"))
    parser.add_argument("--reset", action="store_true", help="Reset API history to the snapshot first")
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument("--start-step", type=int)
    parser.add_argument("--end-step", type=int)
    parser.add_argument("--sleep", type=float, default=0.0, help="Seconds to wait between batches (live demo)")
    parser.add_argument("--no-explain", action="store_true")
    parser.add_argument("--output", type=Path, help="Defaults to data/stream/replay_<stream name>.parquet")
    args = parser.parse_args()

    stream = pd.read_parquet(args.stream)
    if args.start_step is not None:
        stream = stream[stream["step"] >= args.start_step]
    if args.end_step is not None:
        stream = stream[stream["step"] <= args.end_step]
    if not stream["step"].is_monotonic_increasing:
        raise SystemExit("Stream rows must be in chronological order")
    output = args.output or args.stream.with_name(args.stream.stem.replace("stream_", "replay_") + ".parquet")

    client = InProcessClient() if args.in_process else HttpClient(args.api_url, args.admin_token)
    if args.reset:
        print("Reset:", client.reset(), flush=True)
    health = client.health()
    print("API:", health, flush=True)
    if stream["step"].iloc[0] < health["history_step"]:
        raise SystemExit(
            f"API history is at step {health['history_step']}; rerun with --reset or a later --start-step"
        )

    send = stream[SEND_COLUMNS]
    logs, started = [], time.perf_counter()
    total = len(send)
    for batch_number, start in enumerate(range(0, total, args.batch_size)):
        batch = send.iloc[start:start + args.batch_size]
        sent = time.perf_counter()
        response = client.predict({
            "transactions": to_records(batch),
            "update_history": True,
            "explain": not args.no_explain,
            "return_features": True,
        })
        round_trip = (time.perf_counter() - sent) * 1000
        frame = pd.json_normalize(response["predictions"], max_level=1)
        frame.columns = [column.replace("features.", "f_") for column in frame.columns]
        frame["reasons"] = [json.dumps(value) if value else None for value in frame.get("reasons", [None] * len(frame))]
        frame["batch"] = batch_number
        frame["amount"] = batch["amount"].to_numpy()
        frame["server_latency_ms"] = response["latency_ms"]
        frame["round_trip_ms"] = round_trip
        frame["model_version"] = response["model_version"]
        logs.append(frame)
        done = min(start + args.batch_size, total)
        if batch_number % 25 == 0 or done == total:
            scored = frame["in_scope"].sum()
            print(f"  batch {batch_number:4d}: rows {done:7d}/{total} step {int(batch['step'].iloc[-1])} "
                  f"scored {scored} alerts {(frame['decision'].isin(['review', 'priority_review'])).sum()} "
                  f"server {response['latency_ms']:.0f} ms, round trip {round_trip:.0f} ms", flush=True)
        if args.sleep:
            time.sleep(args.sleep)

    log = pd.concat(logs, ignore_index=True)
    labels = stream[[column for column in LABEL_COLUMNS if column in stream]].reset_index(drop=True)
    if not (log["transaction_id"].to_numpy() == labels["transaction_id"].to_numpy()).all():
        raise RuntimeError("API responses are not aligned with the stream rows")
    log = pd.concat([log, labels.drop(columns="transaction_id")], axis=1)
    output.parent.mkdir(parents=True, exist_ok=True)
    log.to_parquet(output, index=False)

    elapsed = time.perf_counter() - started
    scored = log[log["in_scope"]]
    print(f"Wrote {output}: {len(log)} rows in {elapsed:.1f}s ({len(log) / elapsed:.0f} rows/s), "
          f"{len(scored)} scored, {scored['decision'].isin(['review', 'priority_review']).sum()} alerts")


if __name__ == "__main__":
    sys.exit(main())
