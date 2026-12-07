import unittest

import pandas as pd

from scripts.evaluate_rule_baselines import evaluate_rule_baselines


class RuleBaselineTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({
            "isFraud": [1, 1, 0, 0, 1, 0],
            "isFlaggedFraud": [1, 0, 0, 0, 0, 0],
            "amount": [100.0, 700000.0, 900000.0, 100.0, 200.0, 200.0],
        })

    def test_rule_metrics_and_missed_amount(self):
        rows = {row["rule"]: row for row in evaluate_rule_baselines(self.rows)}
        flagged = rows["isFlaggedFraud"]
        self.assertEqual((flagged["tp"], flagged["fp"], flagged["fn"]), (1, 0, 2))
        self.assertEqual(flagged["missed_fraud_amount"], 700200.0)

        amount = rows["amount_above_eda_cutoff"]
        self.assertEqual((amount["tp"], amount["fp"], amount["fn"]), (1, 1, 2))
        self.assertEqual(amount["missed_fraud_amount"], 300.0)

        combined = rows["isFlaggedFraud_or_amount_above_cutoff"]
        self.assertEqual((combined["tp"], combined["fp"], combined["fn"]), (2, 1, 1))
        self.assertEqual(combined["missed_fraud_amount"], 200.0)

    def test_cost_requires_both_assumptions(self):
        with self.assertRaises(ValueError):
            evaluate_rule_baselines(self.rows, review_cost_per_fp=5)

    def test_cost_is_only_reported_when_explicit(self):
        rows = {row["rule"]: row for row in evaluate_rule_baselines(
            self.rows, review_cost_per_fp=5, loss_fraction=0.1
        )}
        self.assertEqual(
            rows["isFlaggedFraud_or_amount_above_cutoff"]["total_cost"], 25.0
        )


if __name__ == "__main__":
    unittest.main()
