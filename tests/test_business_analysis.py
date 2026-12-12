import unittest

import pandas as pd

from scripts.audit_context_overlap import overlap
from scripts.cost_analysis import operating_points, sensitivity


class BusinessAnalysisTests(unittest.TestCase):
    def test_account_overlap_counts_each_row_once(self):
        frame = pd.DataFrame([
            (1, "A", "B", 0), (281, "C", "D", 1), (282, "B", "A", 1),
            (283, "C", "E", 1), (284, "D", "E", 1)
        ], columns=["step", "nameOrig", "nameDest", "isFraud"])
        self.assertEqual(overlap(frame), (2, 1))

    def test_holdout_confusion_matrix_and_metrics(self):
        points = operating_points()
        row = points.query("period == 'test' and policy == 'Full'").iloc[0]
        self.assertEqual((row.tp, row.fp, row.fn, row.tn), (431, 393, 281, 423815))
        self.assertAlmostEqual(row.fpr, 393 / 424208)
        self.assertAlmostEqual(row.f1, 862 / 1536)
        self.assertEqual(set(points.loc[points.period != "validation", "policy"]), {"Base", "Full"})

    def test_scenarios_keep_both_cost_terms(self):
        grid = sensitivity(operating_points())
        self.assertEqual(len(grid), 72)
        self.assertFalse(grid.duplicated(["period", "policy", "review_cost_per_fp", "loss_fraction"]).any())
        row = grid.query("period == 'test' and policy == 'Full' and review_cost_per_fp == 1000 and loss_fraction == 0.1").iloc[0]
        self.assertAlmostEqual(row.total_cost, 393000 + 117327354.19 * 0.1)


if __name__ == "__main__":
    unittest.main()
