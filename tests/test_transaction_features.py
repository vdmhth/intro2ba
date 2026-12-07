import unittest

import numpy as np
import pandas as pd

from src.fraud.features.transactions import build_features


class TransactionFeatureTests(unittest.TestCase):
    def test_history_uses_all_earlier_rows_and_respects_window_and_ties(self):
        transactions = pd.DataFrame(
            {
                "step": [1, 23, 24, 24, 25],
                "nameDest": ["A", "B", "A", "A", "A"],
                "type": ["PAYMENT", "TRANSFER", "TRANSFER", "CASH_OUT", "TRANSFER"],
                "amount": [10, 20, 30, 40, 50],
                "isFraud": [0, 0, 0, 1, 0],
            }
        )
        features = build_features(transactions)
        self.assertEqual(features["dest_prior_count"].tolist(), [0, 0, 1, 2, 3])
        self.assertEqual(features["dest_recv_24h"].tolist(), [0, 0, 1, 2, 2])
        self.assertEqual(features["dest_steps_since_last"].iloc[2:].tolist(), [23, 0, 1])
        self.assertEqual(features["is_new_dest"].tolist(), [1, 1, 0, 0, 0])
        self.assertTrue(pd.isna(features.loc[1, "dest_steps_since_last"]))
        self.assertNotIn("isFraud", features)
        pd.testing.assert_frame_equal(features.iloc[:3], build_features(transactions.iloc[:3]))

    def test_rejects_out_of_order_steps(self):
        transactions = pd.DataFrame(
            {"step": [2, 1], "nameDest": ["A", "A"], "type": ["PAYMENT", "TRANSFER"], "amount": [1, 2]}
        )
        with self.assertRaisesRegex(ValueError, "chronological order"):
            build_features(transactions)

    def test_amount_history_excludes_current_amount_and_ignores_missing_amounts(self):
        transactions = pd.DataFrame(
            {
                "step": [1, 2, 24, 24, 25, 25, 48],
                "nameDest": ["A", "B", "A", "A", "A", "B", "A"],
                "type": ["PAYMENT"] * 7,
                "amount": [10.0, 100.0, np.nan, 20.0, 30.0, 200.0, 40.0],
            }
        )
        features = build_features(transactions, include_amount_history=True)
        self.assertEqual(features["dest_amount_24h"].tolist(), [0, 0, 10, 10, 20, 100, 30])
        np.testing.assert_allclose(
            features["amount_log_vs_dest_prior_mean"],
            [
                np.nan, np.nan, np.nan, np.log(21 / 11), np.log(31 / 16),
                np.log(201 / 101), np.log(41 / 21),
            ],
        )
        pd.testing.assert_frame_equal(
            features.iloc[:4], build_features(transactions.iloc[:4], include_amount_history=True)
        )

    def test_cash_out_history_respects_type_recipient_and_same_hour_order(self):
        transactions = pd.DataFrame(
            {
                "step": [1, 3, 6, 6, 7, 12],
                "nameDest": ["A", "B", "A", "A", "A", "B"],
                "type": ["CASH_OUT", "CASH_OUT", "TRANSFER", "CASH_OUT", "PAYMENT", "TRANSFER"],
                "amount": [10] * 6,
            }
        )
        features = build_features(transactions, include_cash_out_history=True)
        self.assertEqual(features["dest_cash_out_6h"].tolist(), [0, 0, 1, 1, 1, 0])
        np.testing.assert_allclose(features["dest_steps_since_cash_out"], [np.nan, np.nan, 5, 5, 1, 9])
        pd.testing.assert_frame_equal(
            features.iloc[:4], build_features(transactions.iloc[:4], include_cash_out_history=True)
        )

    def test_recipient_profile_excludes_current_and_keeps_prior_max_across_missing(self):
        transactions = pd.DataFrame(
            {
                "step": [1, 1, 1, 2, 24, 25],
                "nameDest": ["A", "B", "A", "A", "A", "A"],
                "type": ["TRANSFER", "TRANSFER", "CASH_OUT", "PAYMENT", "TRANSFER", "CASH_OUT"],
                "amount": [5.0, 1000.0, 9.0, np.nan, 7.0, 4.0],
            }
        )
        features = build_features(transactions, include_recipient_profile=True)
        self.assertEqual(features["dest_recv_same_step"].tolist(), [0, 0, 1, 0, 0, 0])
        self.assertEqual(features["dest_transfer_recv_24h"].tolist(), [0, 0, 1, 1, 1, 1])
        np.testing.assert_allclose(
            features["amount_log_vs_dest_prior_max"],
            [np.nan, np.nan, np.log(10 / 6), np.nan, np.log(8 / 10), np.log(5 / 10)],
        )
        pd.testing.assert_frame_equal(
            features.iloc[:4], build_features(transactions.iloc[:4], include_recipient_profile=True)
        )
