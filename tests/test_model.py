import importlib
import os
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from app.audio_features import FEATURE_NAMES


class DummyModel:
    def __init__(self, score: float = 0.0):
        self.score = float(score)

    def decision_function(self, x):
        return np.full(len(x), self.score, dtype=np.float32)


def write_artifact(path: Path, machine: str, model_type: str = "IsolationForest") -> None:
    artifact = {
        "model": DummyModel(),
        "model_type": model_type,
        "machine_type": machine,
        "feature_names": FEATURE_NAMES,
        "threshold": -0.05,
        "calibration": {"low": -0.1, "median": 0.0, "high": 0.1},
        "created_at": "2026-11-29T00:00:00+00:00",
        "evaluation": {"roc_auc": 0.6, "recall": 0.1},
    }
    joblib.dump(artifact, path)


def artifact_with_score(score: float, threshold: float = -0.05) -> dict:
    return {
        "model": DummyModel(score),
        "model_type": "IsolationForest",
        "machine_type": "fan",
        "feature_names": FEATURE_NAMES,
        "threshold": threshold,
        "calibration": {"low": -0.1, "median": 0.0, "high": 0.1},
        "evaluation": {"roc_auc": 0.6, "recall": 0.1},
    }


class ScoringTests(unittest.TestCase):
    def test_score_below_threshold_is_unusual(self) -> None:
        import app.model as model_module

        model = model_module.AnomalyModel(artifact_with_score(score=-0.2))
        result = model.predict(np.zeros(len(FEATURE_NAMES), dtype=np.float32))
        self.assertEqual(result["verdict"], "Unusual")
        self.assertEqual(result["status"], "Unusual")
        self.assertTrue(result["is_anomaly"])
        self.assertEqual(result["anomaly_score"], 0.2)
        self.assertEqual(result["threshold"], 0.05)
        self.assertEqual(result["health_score"], 0.0)

    def test_high_score_is_normal(self) -> None:
        import app.model as model_module

        model = model_module.AnomalyModel(artifact_with_score(score=0.08))
        result = model.predict(np.zeros(len(FEATURE_NAMES), dtype=np.float32))
        self.assertEqual(result["verdict"], "Normal")
        self.assertEqual(result["status"], "Normal")
        self.assertFalse(result["is_anomaly"])
        self.assertAlmostEqual(result["anomaly_score"], -0.08)
        self.assertEqual(result["health_score"], 90.0)

    def test_mid_score_below_threshold_anomaly_is_normal(self) -> None:
        import app.model as model_module

        model = model_module.AnomalyModel(artifact_with_score(score=-0.03))
        result = model.predict(np.zeros(len(FEATURE_NAMES), dtype=np.float32))
        self.assertEqual(result["verdict"], "Normal")
        self.assertFalse(result["is_anomaly"])
        self.assertAlmostEqual(result["anomaly_score"], 0.03)
        self.assertLess(result["health_score"], 40.0)
        self.assertNotIn(result["verdict"], {"watch", "healthy", "abnormal"})

    def test_feature_order_mismatch_rejected(self) -> None:
        import app.model as model_module

        artifact = artifact_with_score(score=0.0)
        artifact["feature_names"] = list(reversed(FEATURE_NAMES))
        with self.assertRaises(ValueError):
            model_module.AnomalyModel(artifact)


class ModelRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        os.environ.pop("STETHOS_MODEL_PATH", None)
        os.environ["STETHOS_MODEL_DIR"] = str(self.dir)
        import app.model as model_module

        self.model_module = importlib.reload(model_module)

    def tearDown(self) -> None:
        os.environ.pop("STETHOS_MODEL_DIR", None)
        os.environ.pop("STETHOS_MODEL_PATH", None)
        self.tmp.cleanup()

    def test_loads_one_model_per_machine(self) -> None:
        write_artifact(self.dir / "fan_primary.joblib", "fan")
        write_artifact(self.dir / "bearing_primary.joblib", "bearing")

        models = self.model_module.load_models()

        self.assertEqual(sorted(models), ["bearing", "fan"])
        self.assertEqual(models["fan"].machine_type, "fan")

    def test_prefers_primary_artifact_over_smoke(self) -> None:
        write_artifact(self.dir / "fan_smoke.joblib", "fan")
        write_artifact(self.dir / "fan_primary.joblib", "fan")

        models = self.model_module.load_models()

        self.assertEqual(sorted(models), ["fan"])

    def test_prefers_primary_artifact_over_valtest(self) -> None:
        write_artifact(self.dir / "fan_primary.joblib", "fan", "Primary")
        write_artifact(self.dir / "fan_valtest.joblib", "fan", "Valtest")

        models = self.model_module.load_models()

        self.assertEqual(sorted(models), ["fan"])
        self.assertEqual(models["fan"].model_type, "Primary")

    def test_skips_unreadable_artifacts(self) -> None:
        (self.dir / "broken.joblib").write_bytes(b"not a model")
        write_artifact(self.dir / "fan_primary.joblib", "fan")

        models = self.model_module.load_models()

        self.assertEqual(sorted(models), ["fan"])


if __name__ == "__main__":
    unittest.main()
