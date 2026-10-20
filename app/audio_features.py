from pathlib import Path

import librosa
import numpy as np


def extract_audio_features(file_path: str) -> dict:
    """
    Extract numerical audio features from a WAV file.
    These features can later be used by the Stethos AI model.
    """

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    # Load audio as mono at a consistent sample rate.
    audio, sample_rate = librosa.load(
        str(path),
        sr=22050,
        mono=True
    )

    if audio.size == 0:
        raise ValueError("The audio file contains no usable audio.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("The audio contains invalid numerical values.")

    # Calculate acoustic features.
    rms = librosa.feature.rms(y=audio)[0]
    centroid = librosa.feature.spectral_centroid(
        y=audio, sr=sample_rate
    )[0]
    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio, sr=sample_rate
    )[0]
    rolloff = librosa.feature.spectral_rolloff(
        y=audio, sr=sample_rate
    )[0]
    zero_crossing = librosa.feature.zero_crossing_rate(audio)[0]

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=13
    )

    # Summarize features into a fixed-length numerical vector.
    features = {
        "duration_seconds": round(len(audio) / sample_rate, 3),
        "sample_rate": sample_rate,
        "rms_mean": float(np.mean(rms)),
        "rms_std": float(np.std(rms)),
        "spectral_centroid_mean": float(np.mean(centroid)),
        "spectral_bandwidth_mean": float(np.mean(bandwidth)),
        "spectral_rolloff_mean": float(np.mean(rolloff)),
        "zero_crossing_rate_mean": float(np.mean(zero_crossing)),
    }

    for index in range(13):
        features[f"mfcc_{index + 1}_mean"] = float(
            np.mean(mfcc[index])
        )

    # Ensure the returned values are safe to serialize as JSON.
    if not all(np.isfinite(value) for value in features.values()):
        raise ValueError("Feature extraction produced invalid values.")

    return features