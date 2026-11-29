import unittest

import numpy as np

from app.baselines import PCAReconstructionModel


class BaselineModelTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        self.train = rng.normal(size=(120, 12)).astype(np.float32)
        self.normal = rng.normal(size=(20, 12)).astype(np.float32)
        self.anomaly = (rng.normal(size=(20, 12)) + 8.0).astype(np.float32)

    def test_pca_scores_separate_shifted_anomalies(self) -> None:
        for scaler in ("standard", "robust"):
            model = PCAReconstructionModel(n_components=0.95, seed=42, scaler=scaler)
            model.fit(self.train)

            normal_scores = model.decision_function(self.normal)
            anomaly_scores = model.decision_function(self.anomaly)

            self.assertEqual(normal_scores.shape, (20,))
            self.assertTrue(np.all(np.isfinite(normal_scores)))
            self.assertLess(float(np.mean(anomaly_scores)), float(np.mean(normal_scores)))

    def test_component_count_and_scaler_are_saved(self) -> None:
        model = PCAReconstructionModel(n_components=4, seed=7, scaler="robust")
        model.fit(self.train)
        self.assertEqual(model.pca.n_components_, 4)
        self.assertEqual(model.scaler_name, "robust")


if __name__ == "__main__":
    unittest.main()
