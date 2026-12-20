"""API consistency test on the golden sets, plus contract checks.

Needs catboost, fastapi and the serving artifacts in models/ (see scripts/build_serving_artifacts.py).
"""

import importlib.util
import os
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden"
READY = (
    importlib.util.find_spec("catboost") is not None
    and importlib.util.find_spec("fastapi") is not None
    and (ROOT / "models" / "serving.json").exists()
    and (GOLDEN / "golden_features.parquet").exists()
)


def records(frame):
    frame = frame.astype(object).where(frame.notna(), None)
    return [{k: (v.item() if isinstance(v, np.generic) else v) for k, v in row.items()}
            for row in frame.to_dict("records")]


@unittest.skipUnless(READY, "serving artifacts or API dependencies are missing")
class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient

        from app.api.main import app

        cls.context = TestClient(app)
        cls.client = cls.context.__enter__()
        cls.model = cls.client.get("/model").json()

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def setUp(self):
        self.client.post("/admin/reset")

    def test_health_and_model_metadata(self):
        health = self.client.get("/health").json()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["history_step"], self.model["periods"]["test_end"])
        self.assertEqual(self.model["input_columns"][:2], ["amount_log", "type"])

    def test_engineered_golden_rows_match_offline_scores(self):
        golden = pd.read_parquet(GOLDEN / "golden_features.parquet")
        response = self.client.post("/predict/features",
                                    json={"rows": records(golden[self.model["input_columns"]])})
        self.assertEqual(response.status_code, 200, response.text)
        np.testing.assert_allclose(response.json()["scores"], golden["expected_score"], rtol=0, atol=1e-9)

    def test_raw_stream_golden_rows_match_offline_features_and_scores(self):
        stream = pd.read_parquet(GOLDEN / "golden_stream.parquet").head(6000)
        columns = ["transaction_id", "step", "type", "amount", "nameOrig", "nameDest", "user_agent",
                   "orig_account_age", "dest_account_age", "address_mismatch", "failed_attempts",
                   "distance_to_billing"]
        predictions = []
        for start in range(0, len(stream), 1500):
            response = self.client.post("/predict", json={
                "transactions": records(stream[columns].iloc[start:start + 1500]), "return_features": True,
            })
            self.assertEqual(response.status_code, 200, response.text)
            predictions.extend(response.json()["predictions"])
        result = pd.json_normalize(predictions)
        scoped = result["in_scope"].to_numpy()
        np.testing.assert_array_equal(scoped, stream["expected_score"].notna().to_numpy())
        np.testing.assert_array_equal(result.loc[scoped, "features.dest_prior_count"],
                                      stream.loc[scoped, "expected_dest_prior_count"])
        np.testing.assert_array_equal(result.loc[scoped, "features.dest_recv_24h"],
                                      stream.loc[scoped, "expected_dest_recv_24h"])
        np.testing.assert_allclose(result.loc[scoped, "score"].astype(float),
                                   stream.loc[scoped, "expected_score"], rtol=0, atol=1e-9)

    def test_out_of_order_batches_are_rejected_and_what_if_leaves_history_alone(self):
        row = {"step": 401, "type": "TRANSFER", "amount": 1000.0, "nameDest": "C1", "user_agent": "iOS",
               "orig_account_age": 300, "dest_account_age": 300, "address_mismatch": 0,
               "failed_attempts": 0, "distance_to_billing": 0}
        self.assertEqual(self.client.post("/predict", json={"transactions": [row]}).status_code, 200)
        stale = self.client.post("/predict", json={"transactions": [{**row, "step": 400}]})
        self.assertEqual(stale.status_code, 409)
        before = self.client.get("/health").json()["history_updates"]
        what_if = self.client.post("/predict", json={"transactions": [{**row, "step": 400}],
                                                     "update_history": False, "explain": True})
        self.assertEqual(what_if.status_code, 200)
        self.assertEqual(self.client.get("/health").json()["history_updates"], before)

    def test_out_of_scope_and_missing_context_fields(self):
        response = self.client.post("/predict", json={"transactions": [
            {"step": 400, "type": "PAYMENT", "amount": 50.0, "nameDest": "M123"},
            {"step": 400, "type": "CASH_OUT", "amount": 9000.0, "nameDest": "C77"},
        ], "explain": True})
        self.assertEqual(response.status_code, 200, response.text)
        payment, cash_out = response.json()["predictions"]
        self.assertEqual(payment["decision"], "not_scored")
        self.assertIsNone(payment["score"])
        self.assertTrue(0.0 <= cash_out["score"] <= 1.0)

    def test_validation_errors(self):
        bad = self.client.post("/predict", json={"transactions": [
            {"step": -1, "type": "REFUND", "amount": -5, "nameDest": ""}]})
        self.assertEqual(bad.status_code, 422)

    def test_flagged_transactions_carry_reasons(self):
        golden = pd.read_parquet(GOLDEN / "golden_stream.parquet")
        flagged = golden[golden["expected_score"] >= self.model["thresholds"]["review"]].head(1)
        self.assertEqual(len(flagged), 1)
        row = records(flagged[["step", "type", "amount", "nameDest", "user_agent", "orig_account_age",
                               "dest_account_age", "address_mismatch", "failed_attempts",
                               "distance_to_billing"]])[0]
        prediction = self.client.post("/predict", json={"transactions": [row], "update_history": False,
                                                        "explain": True}).json()["predictions"][0]
        self.assertIn(prediction["decision"], ("review", "priority_review"))
        self.assertTrue(prediction["reasons"])
        self.assertGreater(prediction["reasons"][0]["contribution"], 0)

    def test_metrics_endpoint_tracks_requests_and_alerts(self):
        before = self.client.get("/metrics").json()["requests"]
        self.client.post("/predict", json={"transactions": [
            {"step": 400, "type": "TRANSFER", "amount": 50000.0, "nameDest": "C99999"}
        ], "update_history": False})
        after = self.client.get("/metrics").json()
        self.assertEqual(after["requests"], before + 1)
        self.assertIsNotNone(after["latency_ms_p50"])

    def test_admin_reset_enforces_token_when_configured(self):
        with mock.patch.dict(os.environ, {"ADMIN_TOKEN": "secret-test-token"}):
            self.assertEqual(self.client.post("/admin/reset").status_code, 401)
            self.assertEqual(
                self.client.post("/admin/reset", headers={"X-Admin-Token": "wrong"}).status_code, 401
            )
            ok = self.client.post("/admin/reset", headers={"X-Admin-Token": "secret-test-token"})
            self.assertEqual(ok.status_code, 200)


if __name__ == "__main__":
    unittest.main()
