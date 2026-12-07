import unittest
from fraud.evaluation.metrics import binary_metrics, cost_metrics

class MetricsTests(unittest.TestCase):
    def test_binary_metrics(self):
        m = binary_metrics([1,1,0,0], [1,0,1,0], amounts=[100,200,10,20])
        self.assertEqual((m["tp"],m["tn"],m["fp"],m["fn"]), (1,1,1,1))
        self.assertAlmostEqual(m["precision"], .5)
        self.assertAlmostEqual(m["recall"], .5)
        self.assertAlmostEqual(m["f1"], .5)
        self.assertEqual(m["missed_fraud_amount"], 200)
        self.assertAlmostEqual(m["missed_fraud_amount_fraction"], 2/3)

    def test_cost_requires_explicit_assumptions(self):
        m = cost_metrics(false_positives=10, missed_fraud_amount=1000)
        self.assertIsNone(m["total_cost"])
        m = cost_metrics(false_positives=10, missed_fraud_amount=1000,
                         review_cost_per_fp=2, loss_fraction=.5)
        self.assertEqual(m["total_cost"], 520)

    def test_invalid_lengths(self):
        with self.assertRaises(ValueError):
            binary_metrics([1], [0,1])

if __name__ == "__main__":
    unittest.main()
