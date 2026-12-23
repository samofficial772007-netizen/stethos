"""Load and run the trained Stethos anomaly-detection model.

The saved artifact contains the sklearn model plus the exact feature order and
calibration values it was trained with. Loading validates the feature order so
a stale model can never silently receive the wrong columns.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import joblib
import numpy as np

from app.audio_features import FEATURE_NAMES
from app.baselines import PCAReconstructionModel  # noqa: F401 - needed for joblib unpickle

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "fan_isolation_forest.joblib"

REQUIRED_KEYS = {"model", "feature_names", "threshold", "calibration"}


def get_model_path() -> Path:
    """Allow tests and deployments to override the model location."""
    return Path(os.environ.get("STETHOS_MODEL_PATH", DEFAULT_MODEL_PATH))


def get_model_dir() -> Path:
    """Directory containing one artifact per machine type."""
    return Path(os.environ.get("STETHOS_MODEL_DIR", DEFAULT_MODEL_PATH.parent))


class AnomalyModel:
    """Thin wrapper around the sklearn Isolation Forest artifact."""

    def __init__(self, artifact: dict) -> None:
        missing = REQUIRED_KEYS - set(artifact)
        if missing:
            raise ValueError(
                f"Model artifact is missing keys: {sorted(missing)}"
            )

        self.model = artifact["model"]
        self.feature_names = list(artifact["feature_names"])
        self.threshold = float(artifact["threshold"])
        self.score_low = float(artifact["calibration"]["low"])
        self.score_high = float(artifact["calibration"]["high"])
        model_type = str(artifact.get("model_type", "IsolationForest"))
        if model_type == "IsolationForest" and hasattr(self.model, "named_steps"):
            model_type = "IsolationForest+Scaler"
        if self.model.__class__.__name__ == "PCAReconstructionModel":
            model_type = "PCAReconstruction"
        self.model_type = model_type
        self.machine_type = str(artifact.get("machine_type", "unknown"))
        self.created_at = artifact.get("created_at")
        evaluation = artifact.get("evaluation") or {}
        self.evaluation = {
            "roc_auc": evaluation.get("roc_auc"),
            "recall": evaluation.get("recall"),
            "precision": evaluation.get("precision"),
            "f1": evaluation.get("f1"),
        }

        if self.feature_names != FEATURE_NAMES:
            raise ValueError(
                "Model feature order does not match the current pipeline. "
                "Retrain the model with ml/train.py."
            )

        if self.score_high <= self.score_low:
            raise ValueError("Model calibration range is invalid.")

    def predict(self, vector: np.ndarray) -> dict:
        vector = np.asarray(vector, dtype=np.float32).reshape(1, -1)

        if vector.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected {len(self.feature_names)} features, "
                f"got {vector.shape[1]}."
            )

        raw_score = float(self.model.decision_function(vector)[0])
        # IsolationForest returns higher values for normal sounds. Expose an
        # anomaly score with the opposite direction: higher = more unusual.
        anomaly_score = -raw_score
        anomaly_threshold = -self.threshold
        is_anomaly = raw_score < self.threshold
        verdict = "Unusual" if is_anomaly else "Normal"

        span = self.score_high - self.score_low
        health = 100.0 * (raw_score - self.score_low) / span
        health = float(np.clip(health, 0.0, 100.0))

        evaluation_note = ""
        roc_auc = self.evaluation.get("roc_auc")
        recall = self.evaluation.get("recall")
        if roc_auc is not None and recall is not None and (roc_auc < 0.65 or recall < 0.2):
            evaluation_note = (
                f" Evaluation on held-out {self.machine_type} data was weak "
                f"(ROC-AUC {roc_auc:.3f}, recall {recall:.3f}); treat as experimental."
            )

        return {
            "available": True,
            "model": self.model_type,
            "machine_type": self.machine_type,
            "verdict": verdict,
            # Kept equal to verdict so existing history/API storage stays simple.
            "status": verdict,
            "is_anomaly": is_anomaly,
            "anomaly_score": round(anomaly_score, 6),
            "threshold": round(anomaly_threshold, 6),
            "health_score": round(health, 1),
            "trained_at": self.created_at,
            "evaluation": self.evaluation,
            "note": (
                "Anomaly score is higher when a sound differs more from the "
                "normal training baseline. Not a certified industrial diagnosis."
                + evaluation_note
            ),
        }


def _register_legacy_pickle_names() -> None:
    """Allow artifacts saved before the class moved into app.baselines to load.

    Early training runs defined PCAReconstructionModel in the training script's
    __main__ module, so joblib recorded `__main__.PCAReconstructionModel`.
    """
    import __main__

    if not hasattr(__main__, "PCAReconstructionModel"):
        setattr(__main__, "PCAReconstructionModel", PCAReconstructionModel)


def load_model(path: Path | None = None) -> AnomalyModel | None:
    """Load the artifact, or return None when no model is installed yet."""
    model_path = path or get_model_path()

    if not model_path.is_file():
        logger.warning(
            "No model found at %s; analysis will run without a health verdict.",
            model_path,
        )
        return None

    _register_legacy_pickle_names()
    artifact = joblib.load(model_path)
    model = AnomalyModel(artifact)
    logger.info(
        "Loaded %s model for %s from %s",
        model.model_type,
        model.machine_type,
        model_path,
    )
    return model


def load_models() -> dict[str, AnomalyModel]:
    """Load every usable model artifact, keyed by machine type.

    An explicit STETHOS_MODEL_PATH takes priority and yields a single entry.
    Otherwise the models directory is scanned for *.joblib artifacts.
    """
    explicit_path = os.environ.get("STETHOS_MODEL_PATH")
    if explicit_path:
        model = load_model(Path(explicit_path))
        return {model.machine_type: model} if model is not None else {}

    models: dict[str, AnomalyModel] = {}
    selected_paths: dict[str, Path] = {}
    model_dir = get_model_dir()

    if not model_dir.is_dir():
        logger.warning("Model directory does not exist: %s", model_dir)
        return models

    def artifact_rank(path: Path) -> int:
        name = path.stem.lower()
        if "_primary" in name:
            return 0
        if any(token in name for token in ("smoke", "quick", "valtest", "experiment", "test")):
            return 2
        return 1

    for path in sorted(model_dir.glob("*.joblib")):
        try:
            model = load_model(path)
        except Exception as error:
            logger.warning("Skipping unreadable model artifact: %s (%s)", path, error)
            continue
        if model is None:
            continue
        existing = models.get(model.machine_type)
        if existing is None:
            models[model.machine_type] = model
            selected_paths[model.machine_type] = path
            continue
        existing_path = selected_paths[model.machine_type]
        if artifact_rank(path) < artifact_rank(existing_path):
            models[model.machine_type] = model
            selected_paths[model.machine_type] = path

    logger.info("Loaded models for machines: %s", sorted(models))
    return models
