import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import joblib
import numpy as np

from app.audio_features import FEATURE_NAMES, extract_feature_vector, load_audio

REPO = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = REPO / "ml" / "train.py"


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = 16_000) -> None:
    pcm = np.clip(samples, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm16.tobytes())


class TrainScriptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_trains_artifact_compatible_with_app_model(self) -> None:
        normal_dir = self.root / "normal"
        normal_dir.mkdir()
        output = self.root / "models" / "model.joblib"

        rng = np.random.default_rng(0)
        t = np.arange(16_000, dtype=np.float32) / 16_000
        for index in range(8):
            frequency = 220.0 + index * 40.0
            samples = 0.2 * np.sin(2.0 * np.pi * frequency * t)
            samples = samples + 0.01 * rng.standard_normal(t.size)
            write_wav(normal_dir / f"normal_{index}.wav", samples.astype(np.float32))

        result = subprocess.run(
            [
                sys.executable,
                str(TRAIN_SCRIPT),
                "--normal-dir",
                str(normal_dir),
                "--output",
                str(output),
                "--n-estimators",
                "20",
                "--seed",
                "7",
                "--validation-fraction",
                "0.25",
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)

        self.assertTrue(output.is_file())
        self.assertTrue(output.with_suffix(".training.json").is_file())
        self.assertTrue((output.parent / "feature_schema.json").is_file())

        artifact = joblib.load(output)
        self.assertEqual(artifact["model"].__class__.__name__, "IsolationForest")
        self.assertEqual(artifact["feature_names"], FEATURE_NAMES)
        self.assertEqual(artifact["training"]["files"], 8)
        self.assertEqual(artifact["training"]["calibration_files"], 2)
        self.assertGreater(
            artifact["calibration"]["high"],
            artifact["calibration"]["low"],
        )

        import app.model as model_module

        model = model_module.AnomalyModel(artifact)
        vector = extract_feature_vector(load_audio(normal_dir / "normal_0.wav"))
        prediction = model.predict(vector)
        self.assertTrue(prediction["available"])
        self.assertIn(prediction["verdict"], {"Normal", "Unusual"})
        self.assertTrue(np.isfinite(prediction["anomaly_score"]))

    def test_missing_normal_folder_gives_clear_error(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(TRAIN_SCRIPT),
                "--normal-dir",
                str(self.root / "missing"),
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no wav files found", result.stderr.lower())


if __name__ == "__main__":
    unittest.main()
