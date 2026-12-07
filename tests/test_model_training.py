import unittest
from io import BytesIO

import joblib
import numpy as np
import pandas as pd

from src.fraud.models.training import train_model


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.features = pd.DataFrame(
            {
                "amount_log": np.arange(25, dtype=float),
                "dest_steps_since_last": [np.nan] * 25,
                "type": ["TRANSFER", "CASH_OUT", "PAYMENT", "TRANSFER", "CASH_OUT"] * 5,
            }
        )
        self.labels = pd.Series([0] * 18 + [1] * 7)
        self.validation = pd.DataFrame(
            {"amount_log": [10_000.0], "dest_steps_since_last": [np.nan], "type": ["DEBIT"]}
        )

    def test_all_imbalance_modes_keep_prediction_shape_and_train_scaler(self):
        for strategy in ("none", "weight", "undersample", "smote"):
            with self.subTest(strategy=strategy):
                pipeline = train_model(self.features, self.labels, imbalance=strategy)
                scaler = pipeline["prepare"].named_transformers_["numeric"]["scale"]
                probabilities = pipeline.predict_proba(self.validation)
                self.assertEqual(scaler.mean_[0], 12.0)
                self.assertEqual(pipeline.classes_.tolist(), [0, 1])
                self.assertEqual(probabilities.shape, (1, 2))
                self.assertTrue(np.isfinite(probabilities).all())
                if strategy == "smote":
                    self.assertEqual(type(pipeline["sampler"]).__name__, "SMOTENC")
                    artifact = BytesIO()
                    joblib.dump(pipeline, artifact)
                    artifact.seek(0)
                    np.testing.assert_allclose(
                        joblib.load(artifact).predict_proba(self.validation), probabilities
                    )

    def test_rejects_positional_mismatch_between_features_and_labels(self):
        with self.assertRaisesRegex(ValueError, "same row index"):
            train_model(self.features, self.labels.iloc[::-1])
