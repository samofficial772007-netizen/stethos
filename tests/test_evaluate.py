import contextlib
import importlib
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path

import joblib
import numpy as np

from app.audio_features import FEATURE_NAMES


def write_wav(path: Path, frequency: float, seconds: float = 1.0) -> None:
    sample_rate = 16_000
    samples = int(sample_rate * seconds)
    t = np.arange(samples, dtype=np.float32) / sample_rate
    signal = (0.2 * np.sin(2.0 * np.pi * frequency * t)).astype(np.float32)
    pcm16 = (np.clip(signal, -1.0, 1.0) * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm16.tobytes())


class FeatureScoreModel:
    """Test double: use one extracted feature as a stable decision score."""

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64)[:, 0]


class EvaluateHelpersTests(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluate = importlib.import_module("ml.evaluate")

    def test_select_threshold_uses_target_fpr(self) -> None:
        normal_scores = np.arange(101, dtype=np.float64)
        self.assertAlmostEqual(
            self.evaluate.select_threshold(normal_scores, 0.10),
            10.0,
        )
        with self.assertRaises(ValueError):
            self.evaluate.select_threshold(normal_scores, 0.0)
        with self.assertRaises(ValueError):
            self.evaluate.select_threshold(normal_scores, 1.0)

    def test_metrics_use_lower_decision_score_as_anomaly(self) -> None:
        labels = np.array([0, 0, 1, 1])
        decision_scores = np.array([0.2, 0.1, -0.2, -0.3])
        metrics = self.evaluate.compute_metrics(labels, decision_scores, threshold=0.0)
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["confusion_matrix"], [[2, 0], [0, 2]])
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)
        self.assertEqual(metrics["false_positive_rate"], 0.0)


class EvaluateScriptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.evaluate = importlib.import_module("ml.evaluate")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_evaluate_updates_threshold_and_checks_fresh_clips(self) -> None:
        for folder, frequencies in (
            ("test_normal", (220.0, 260.0)),
            ("test_faulty", (1200.0, 1500.0)),
            ("fresh_normal", (240.0, 280.0)),
            ("fresh_faulty", (1300.0, 1600.0)),
        ):
            for index, frequency in enumerate(frequencies):
                write_wav(
                    self.root / folder / f"clip_{index}.wav",
                    frequency,
                )

        model_path = self.root / "models" / "model.joblib"
        model_path.parent.mkdir(parents=True)
        artifact = {
            "model": FeatureScoreModel(),
            "model_type": "IsolationForest",
            "machine_type": "fan",
            "feature_names": FEATURE_NAMES,
            "threshold": 0.0,
            "calibration": {"low": -10.0, "median": 0.0, "high": 10.0},
            "evaluation": {},
            "created_at": "2026-12-23T00:00:00+00:00",
        }
        joblib.dump(artifact, model_path)

        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = self.evaluate.main([
                "--model",
                str(model_path),
                "--test-normal-dir",
                str(self.root / "test_normal"),
                "--test-faulty-dir",
                str(self.root / "test_faulty"),
                "--fresh-normal-dir",
                str(self.root / "fresh_normal"),
                "--fresh-faulty-dir",
                str(self.root / "fresh_faulty"),
                "--target-fpr",
                "0.05",
            ])

        self.assertEqual(code, 0, msg=stderr.getvalue())
        metrics_path = model_path.with_suffix(".metrics.json")
        self.assertTrue(metrics_path.is_file())
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["test"]["files"], 4)
        self.assertIsNotNone(payload["fresh"])
        self.assertEqual(payload["fresh"]["files"], 4)
        self.assertIn("sweep", payload)

        updated = joblib.load(model_path)
        self.assertEqual(updated["threshold"], payload["threshold"])
        self.assertEqual(updated["calibration"]["low"], payload["threshold"])
        self.assertIn("roc_auc", updated["evaluation"])
        self.assertIn("fresh at same threshold", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
