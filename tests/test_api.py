import importlib
import io
import os
import tempfile
import unittest
import wave
from pathlib import Path

import joblib
import numpy as np
from fastapi.testclient import TestClient

from app.audio_features import FEATURE_NAMES


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "sample_motor.wav"


class DummyModel:
    def __init__(self, score: float):
        self.score = float(score)

    def decision_function(self, x):
        return np.array([self.score] * len(x), dtype=np.float32)


def write_model(path: Path, *, score_low=-0.1, score_high=0.1, threshold=-0.05, score=0.05):
    artifact = {
        "model": DummyModel(score),
        "model_type": "IsolationForest",
        "machine_type": "fan",
        "feature_names": FEATURE_NAMES,
        "threshold": threshold,
        "calibration": {"low": score_low, "median": 0.0, "high": score_high},
        "created_at": "2026-11-28T00:00:00+00:00",
        "evaluation": {"roc_auc": 0.52, "recall": 0.01, "precision": 1.0, "f1": 0.02},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)


def make_wav(duration_seconds: float, sample_rate: int = 16_000) -> bytes:
    """Return a valid mono 16-bit WAV containing silence."""
    frames = int(duration_seconds * sample_rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * frames)
    return buffer.getvalue()


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "test.db"
        self.model_path = Path(self.tmp.name) / "model.joblib"
        os.environ["STETHOS_DB_PATH"] = str(self.db_path)
        os.environ["STETHOS_MODEL_PATH"] = str(self.model_path)

        import app.main as main

        self.main = importlib.reload(main)

    def tearDown(self):
        os.environ.pop("STETHOS_DB_PATH", None)
        os.environ.pop("STETHOS_MODEL_PATH", None)
        self.tmp.cleanup()

    def client(self):
        return TestClient(self.main.app)

    def test_health_without_model(self):
        with self.client() as client:
            response = client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertFalse(body["model_loaded"])

    def test_readiness_reports_database_and_models(self):
        with self.client() as client:
            response = client.get("/api/ready")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["ready"])
        self.assertEqual(body["database"], "ok")
        self.assertEqual(body["models_loaded"], 0)

    def test_analyze_rejects_non_wav(self):
        with self.client() as client:
            response = client.post(
                "/api/analyze",
                files={"file": ("bad.txt", b"abc", "text/plain")},
            )
        self.assertEqual(response.status_code, 400)

    def test_analyze_rejects_empty_wav(self):
        with self.client() as client:
            response = client.post(
                "/api/analyze",
                files={"file": ("empty.wav", b"", "audio/wav")},
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("empty", response.json()["detail"].lower())

    def test_analyze_rejects_renamed_non_wav(self):
        with self.client() as client:
            response = client.post(
                "/api/analyze",
                files={"file": ("fake.wav", b"not really a wav file", "audio/wav")},
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("not a valid wav", response.json()["detail"].lower())

    def test_analyze_rejects_corrupt_wav(self):
        corrupt = b"RIFF" + (36).to_bytes(4, "little") + b"WAVE" + b"\x00" * 100
        with self.client() as client:
            response = client.post(
                "/api/analyze",
                files={"file": ("corrupt.wav", corrupt, "audio/wav")},
            )
            history = client.get("/api/history")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(history.json()["items"], [])

    def test_analyze_rejects_too_short_wav(self):
        with self.client() as client:
            response = client.post(
                "/api/analyze",
                files={"file": ("short.wav", make_wav(0.25), "audio/wav")},
            )
            history = client.get("/api/history")
        self.assertEqual(response.status_code, 400)
        detail = response.json()["detail"]
        self.assertIn("too short", detail.lower())
        self.assertIn("0.25", detail)
        self.assertEqual(history.json()["items"], [])

    def test_analyze_accepts_one_second_wav(self):
        with self.client() as client:
            response = client.post(
                "/api/analyze",
                files={"file": ("one_second.wav", make_wav(1.0), "audio/wav")},
            )
        self.assertEqual(response.status_code, 200)
        self.assertAlmostEqual(response.json()["features"]["duration_seconds"], 1.0, places=2)

    def test_analyze_no_model_saves_history(self):
        with self.client() as client:
            with FIXTURE.open("rb") as handle:
                response = client.post(
                    "/api/analyze",
                    files={"file": ("sample_motor.wav", handle, "audio/wav")},
                )
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertIn("features", body)
            self.assertFalse(body["analysis"]["available"])
            self.assertEqual(body["analysis"]["verdict"], "Unknown")
            self.assertIsNone(body["analysis"]["anomaly_score"])

            history = client.get("/api/history")
        self.assertEqual(history.status_code, 200)
        items = history.json()["items"]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["filename"], "sample_motor.wav")
        self.assertEqual(items[0]["status"], "Unknown")

    def test_unusual_analysis_creates_alert(self):
        write_model(self.model_path, score=-0.2, threshold=-0.05)
        with self.client() as client:
            with FIXTURE.open("rb") as handle:
                response = client.post(
                    "/api/analyze",
                    files={"file": ("sample_motor.wav", handle, "audio/wav")},
                )
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertTrue(body["analysis"]["available"])
            self.assertEqual(body["analysis"]["verdict"], "Unusual")
            self.assertEqual(body["analysis"]["status"], "Unusual")
            self.assertTrue(body["analysis"]["is_anomaly"])
            self.assertEqual(body["analysis"]["anomaly_score"], 0.2)
            self.assertEqual(body["analysis"]["threshold"], 0.05)

            alerts = client.get("/api/alerts?unacknowledged_only=true")
            history = client.get("/api/history")
            self.assertEqual(alerts.status_code, 200)
            items = alerts.json()["items"]
            self.assertEqual(len(items), 1)
            self.assertIn("Unusual sound", items[0]["message"])
            alert_id = items[0]["id"]

            history_items = history.json()["items"]
            self.assertEqual(len(history_items), 1)
            self.assertEqual(history_items[0]["status"], "Unusual")
            self.assertAlmostEqual(history_items[0]["anomaly_score"], 0.2)
            self.assertEqual(history_items[0]["model_name"], "IsolationForest")

            ack = client.post(f"/api/alerts/{alert_id}/acknowledge")
            self.assertEqual(ack.status_code, 200)
            self.assertTrue(ack.json()["acknowledged"])

            alerts_after = client.get("/api/alerts?unacknowledged_only=true")
            self.assertEqual(alerts_after.json()["items"], [])

    def test_normal_analysis_creates_no_alert(self):
        write_model(self.model_path, score=0.08, threshold=-0.05)
        with self.client() as client:
            with FIXTURE.open("rb") as handle:
                response = client.post(
                    "/api/analyze",
                    files={"file": ("sample_motor.wav", handle, "audio/wav")},
                )
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["analysis"]["verdict"], "Normal")
            self.assertFalse(body["analysis"]["is_anomaly"])
            self.assertAlmostEqual(body["analysis"]["anomaly_score"], -0.08)
            alerts = client.get("/api/alerts?limit=10")
            history = client.get("/api/history")
        self.assertEqual(alerts.json()["items"], [])
        self.assertEqual(history.json()["items"][0]["status"], "Normal")
        self.assertAlmostEqual(history.json()["items"][0]["anomaly_score"], -0.08)

    def test_acknowledge_missing_alert_404(self):
        with self.client() as client:
            response = client.post("/api/alerts/9999/acknowledge")
        self.assertEqual(response.status_code, 404)

    def test_unknown_machine_rejected(self):
        write_model(self.model_path, score=0.05)
        with self.client() as client:
            with FIXTURE.open("rb") as handle:
                response = client.post(
                    "/api/analyze",
                    files={"file": ("sample_motor.wav", handle, "audio/wav")},
                    data={"machine": "helicopter"},
                )
        self.assertEqual(response.status_code, 400)
        self.assertIn("helicopter", response.json()["detail"])

    def test_health_lists_loaded_machines(self):
        write_model(self.model_path, score=0.05)
        with self.client() as client:
            response = client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["model_loaded"])
        self.assertIn("fan", body["machines"])


if __name__ == "__main__":
    unittest.main()
