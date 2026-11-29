"""Lightweight anomaly baseline models used by training and inference."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler, StandardScaler


class PCAReconstructionModel:
    """Normal-only baseline: high reconstruction error => anomalous.

    decision_function returns negative reconstruction error so higher = more normal,
    matching sklearn's convention used by the rest of the pipeline.
    """

    def __init__(
        self,
        n_components: float | int = 0.95,
        seed: int = 42,
        scaler: str = "standard",
    ):
        self.n_components = n_components
        self.seed = seed
        self.scaler_name = scaler
        if scaler == "robust":
            self.scaler = RobustScaler()
        else:
            self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components, random_state=seed)

    def fit(self, x: np.ndarray):
        x_scaled = self.scaler.fit_transform(x)
        self.pca.fit(x_scaled)
        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        x_scaled = self.scaler.transform(x)
        reconstructed = self.pca.inverse_transform(self.pca.transform(x_scaled))
        errors = np.mean((x_scaled - reconstructed) ** 2, axis=1)
        return -errors.astype(np.float32)


class MelAutoencoderModel:
    """Small MLP autoencoder over compact mel-spectrogram features.

    Input is a compact vector derived from a log-mel spectrogram. The model learns
    to reconstruct normal sounds; higher reconstruction error means more anomalous.
    """

    def __init__(self, seed: int = 42, max_iter: int = 80):
        self.seed = seed
        self.max_iter = max_iter
        self.scaler = StandardScaler()
        self.model = MLPRegressor(
            hidden_layer_sizes=(128, 32, 128),
            activation="relu",
            solver="adam",
            learning_rate_init=1e-3,
            max_iter=max_iter,
            random_state=seed,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=8,
            batch_size=64,
            verbose=False,
        )

    def fit(self, x: np.ndarray):
        x_scaled = self.scaler.fit_transform(np.asarray(x, dtype=np.float32))
        self.model.fit(x_scaled, x_scaled)
        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        x_scaled = self.scaler.transform(np.asarray(x, dtype=np.float32))
        recon = self.model.predict(x_scaled)
        errors = np.mean((x_scaled - recon) ** 2, axis=1)
        return -errors.astype(np.float32)
