import importlib
import os
import tempfile
import unittest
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

    def test_analyze_rejects_non_wav(self):
        with self.client() as client:
            response = client.post(
                "/api/analyze",
                files={"file": ("bad.txt", b"abc", "text/plain")},
            )
        self.assertEqual(response.status_code, 400)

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
            self.assertEqual(body["analysis"]["status"], "unknown")

            history = client.get("/api/history")
        self.assertEqual(history.status_code, 200)
        items = history.json()["items"]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["filename"], "sample_motor.wav")
        self.assertEqual(items[0]["status"], "unknown")

    def test_abnormal_analysis_creates_alert(self):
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
            self.assertEqual(body["analysis"]["status"], "abnormal")

            alerts = client.get("/api/alerts?unacknowledged_only=true")
            self.assertEqual(alerts.status_code, 200)
            items = alerts.json()["items"]
            self.assertEqual(len(items), 1)
            alert_id = items[0]["id"]

            ack = client.post(f"/api/alerts/{alert_id}/acknowledge")
            self.assertEqual(ack.status_code, 200)
            self.assertTrue(ack.json()["acknowledged"])

            alerts_after = client.get("/api/alerts?unacknowledged_only=true")
            self.assertEqual(alerts_after.json()["items"], [])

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
