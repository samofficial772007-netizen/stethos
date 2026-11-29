import importlib
import os
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from app.audio_features import FEATURE_NAMES


class DummyModel:
    def decision_function(self, x):
        return np.zeros(len(x), dtype=np.float32)


def write_artifact(path: Path, machine: str) -> None:
    artifact = {
        "model": DummyModel(),
        "model_type": "IsolationForest",
        "machine_type": machine,
        "feature_names": FEATURE_NAMES,
        "threshold": -0.05,
        "calibration": {"low": -0.1, "median": 0.0, "high": 0.1},
        "created_at": "2026-11-29T00:00:00+00:00",
        "evaluation": {"roc_auc": 0.6, "recall": 0.1},
    }
    joblib.dump(artifact, path)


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

    def test_skips_unreadable_artifacts(self) -> None:
        (self.dir / "broken.joblib").write_bytes(b"not a model")
        write_artifact(self.dir / "fan_primary.joblib", "fan")

        models = self.model_module.load_models()

        self.assertEqual(sorted(models), ["fan"])


if __name__ == "__main__":
    unittest.main()
