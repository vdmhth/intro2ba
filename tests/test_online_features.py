import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.fraud.features.online import RecipientHistory, encode_account, encode_accounts, transaction_features
from src.fraud.features.transactions import HISTORY_FEATURES, build_features


def random_timeline(seed=0, rows=3000, recipients=60, last_step=150):
    rng = np.random.default_rng(seed)
    names = [f"C{value}" for value in rng.integers(1, 10**10, size=recipients)]
    names += [f"M{value}" for value in rng.integers(1, 10**10, size=recipients // 3)]
    names.append("merchant-without-standard-id")
    return pd.DataFrame({
        "step": np.sort(rng.integers(1, last_step, size=rows)),
        "nameDest": rng.choice(names, size=rows),
        "type": rng.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"], size=rows),
        "amount": rng.gamma(2.0, 5000.0, size=rows).round(2),
    })


class OnlineFeatureTests(unittest.TestCase):
    def test_online_history_matches_offline_features_after_snapshot(self):
        for seed, cutoff in ((0, 40), (1, 75), (2, 1)):
            timeline = random_timeline(seed)
            offline = build_features(timeline)
            history = RecipientHistory.from_transactions(timeline[timeline["step"] <= cutoff])
            later = timeline[timeline["step"] > cutoff]
            # Arrive in several batches, as a replay client would send them.
            bounds = np.linspace(0, len(later), 8).astype(int)
            parts = [transaction_features(later.iloc[a:b], history) for a, b in zip(bounds[:-1], bounds[1:])]
            online = pd.concat(parts)
            for column in ("amount_log", "hour_sin", "hour_cos", *HISTORY_FEATURES):
                np.testing.assert_array_equal(
                    online[column].to_numpy(dtype=float), offline.loc[later.index, column].to_numpy(dtype=float),
                    err_msg=f"{column} differs for seed {seed}",
                )

    def test_snapshot_round_trip_and_reset(self):
        timeline = random_timeline(3)
        history = RecipientHistory.from_transactions(timeline[timeline["step"] <= 50])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.npz"
            history.save(path)
            restored = RecipientHistory.load(path)
        later = timeline[timeline["step"] > 50]
        first = transaction_features(later, restored)
        self.assertEqual(restored.updates, len(later))
        restored.reset()
        self.assertEqual(restored.last_step, restored.snapshot_step)
        pd.testing.assert_frame_equal(first, transaction_features(later, restored))

    def test_what_if_scoring_does_not_change_history(self):
        timeline = random_timeline(4)
        history = RecipientHistory.from_transactions(timeline)
        row = timeline.iloc[[-1]]
        before = transaction_features(row, history, update=False)
        again = transaction_features(row, history, update=False)
        pd.testing.assert_frame_equal(before, again)
        self.assertEqual(history.updates, 0)

    def test_rejects_rows_older_than_history(self):
        timeline = random_timeline(5)
        history = RecipientHistory.from_transactions(timeline[timeline["step"] <= 80])
        with self.assertRaisesRegex(ValueError, "already at step"):
            transaction_features(timeline[timeline["step"] < 70].tail(3), history)

    def test_account_encoding_is_stable_and_vectorised(self):
        names = pd.Series(["C1231006815", "M1979787155", "C1231006815", "odd-name", "C7"])
        keys = encode_accounts(names)
        self.assertEqual(keys.tolist(), [encode_account(name) for name in names])
        self.assertEqual(keys[0], keys[2])
        self.assertNotEqual(encode_account("C1"), encode_account("M1"))
        self.assertLess(keys[3], 0)


if __name__ == "__main__":
    unittest.main()
