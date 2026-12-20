import unittest

import numpy as np
import pandas as pd

from src.fraud.data.generator import BASELINE, CONCEPT_DRIFT, DATA_DRIFT, apply_drift, generate_context
from src.fraud.monitoring.drift import psi, psi_level
from src.fraud.monitoring.performance import windowed_performance
from src.fraud.monitoring.triggers import DEFAULT_TRIGGERS, evaluate_triggers


def transactions(rows=20_000, fraud_rate=0.05, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "nameOrig": [f"C{value}" for value in rng.integers(1, 10**6, rows)],
        "nameDest": [f"C{value}" for value in rng.integers(1, 10**6, rows)],
        "isFraud": (rng.random(rows) < fraud_rate).astype(int),
        "amount": rng.gamma(2.0, 1000.0, rows),
    })


class DriftTests(unittest.TestCase):
    def test_psi_is_zero_for_identical_and_large_for_shifted_data(self):
        rng = np.random.default_rng(1)
        reference = pd.Series(rng.normal(size=20_000))
        self.assertLess(psi(reference, pd.Series(rng.normal(size=20_000))), 0.01)
        self.assertGreater(psi(reference, pd.Series(rng.normal(1.0, 1.0, size=20_000))), 0.25)
        self.assertEqual(psi_level(0.3), "significant")

    def test_categorical_psi_handles_new_categories(self):
        reference = pd.Series(["a"] * 900 + ["b"] * 100)
        current = pd.Series(["a"] * 500 + ["c"] * 500)
        self.assertGreater(psi(reference, current, categorical=True), 1.0)


class GeneratorTests(unittest.TestCase):
    def test_generator_is_seeded_and_account_consistent(self):
        data = transactions()
        first = generate_context(data, BASELINE, seed=3)
        pd.testing.assert_frame_equal(first, generate_context(data, BASELINE, seed=3))
        ages = pd.concat([
            pd.DataFrame({"name": data["nameOrig"], "age": first["orig_account_age"]}),
            pd.DataFrame({"name": data["nameDest"], "age": first["dest_account_age"]}),
        ])
        self.assertEqual(ages.groupby("name")["age"].nunique().max(), 1)
        self.assertTrue(first["distance_to_billing"].between(0, 12000).all())

    def test_drift_presets_change_the_intended_class(self):
        data = transactions()
        base = generate_context(data, BASELINE, seed=1)
        drift = apply_drift(data, DATA_DRIFT, seed=1)
        concept = generate_context(data, CONCEPT_DRIFT, seed=1)
        legit, fraud = data["isFraud"] == 0, data["isFraud"] == 1
        self.assertLess(drift.loc[legit, "orig_account_age"].mean(), base.loc[legit, "orig_account_age"].mean() - 100)
        np.testing.assert_allclose(drift["amount"], (data["amount"] * 1.25).round(2))
        self.assertGreater(concept.loc[fraud, "orig_account_age"].mean(), base.loc[fraud, "orig_account_age"].mean() + 100)
        self.assertLess(concept.loc[fraud, "failed_attempts"].mean(), 0.15)


class TriggerTests(unittest.TestCase):
    def make_log(self, recall_by_day):
        rows = []
        for day, recall in enumerate(recall_by_day):
            for index in range(200):
                fraud = index < 100
                caught = fraud and index < 100 * recall
                rows.append({"step": 400 + day * 24 + index % 24, "in_scope": True, "isFraud": int(fraud),
                             "decision": "review" if caught or index in (150, 151) else "approve",
                             "score": 0.9 if caught else 0.1, "amount": 100.0, "phase": "p"})
        return pd.DataFrame(rows)

    def test_retrain_after_persistent_recall_drop_only(self):
        log = self.make_log([0.9, 0.9, 0.9, 0.3, 0.3, 0.3, 0.3])
        daily = windowed_performance(log, start_step=400)
        quiet_psi = pd.DataFrame({"x": [0.01] * len(daily)})
        triggers = evaluate_triggers(daily, quiet_psi, pd.Series([0.0] * len(daily)), DEFAULT_TRIGGERS)
        self.assertEqual(triggers["status"].iloc[:3].tolist(), ["ok"] * 3)
        self.assertIn("retrain", triggers["status"].tolist())
        first = triggers.index[triggers["status"] == "retrain"][0]
        self.assertGreaterEqual(first, 4)

    def test_persistent_dataset_drift_triggers_without_labels(self):
        log = self.make_log([0.9] * 5)
        daily = windowed_performance(log, start_step=400)
        drift = pd.DataFrame({"a": [0.0, 0.5, 0.5, 0.5, 0.5], "b": [0.0, 0.4, 0.4, 0.4, 0.4]})
        triggers = evaluate_triggers(daily, drift, pd.Series([0.0] * 5), DEFAULT_TRIGGERS)
        self.assertEqual(triggers["status"].tolist(), ["ok", "warning", "warning", "retrain", "retrain"])


if __name__ == "__main__":
    unittest.main()
