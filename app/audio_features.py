"""Canonical audio preprocessing and log-mel feature extraction for Stethos.

Training and inference must use exactly the same pipeline. Every model input is
built from:

    load_audio() -> split_windows() -> extract_window_features()

A recording is split into non-overlapping 1-second windows. For each window we
compute a 64-band log-mel spectrogram and summarize every mel band over time
with its mean and standard deviation (64 + 64 = 128 features per window).

The saved model artifact stores FEATURE_NAMES; never reorder it.
"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

# Canonical audio format. The public dataset is 16 kHz, so the API uses the
# same rate to avoid a train/serve mismatch.
SAMPLE_RATE = 16_000
WINDOW_SECONDS = 1.0
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)

# The API refuses clips below this length instead of zero-padding tiny files.
MIN_AUDIO_SECONDS = 1.0

# Legacy names kept so older training/experiment scripts still import cleanly.
CLIP_SECONDS = WINDOW_SECONDS
CLIP_SAMPLES = WINDOW_SAMPLES

# Log-mel spectrogram settings for one 1-second window.
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 64
MEL_FRAMES = 1 + WINDOW_SAMPLES // HOP_LENGTH  # 32 frames for a 1-second window
N_MFCC = 13

# Fixed feature order: mean of each mel band, then standard deviation of each
# mel band. This list is serialized with the model artifact.
FEATURE_NAMES: list[str] = [
    f"logmel_band_{index:02d}_mean" for index in range(1, N_MELS + 1)
]
FEATURE_NAMES += [
    f"logmel_band_{index:02d}_std" for index in range(1, N_MELS + 1)
]


def load_audio(file_path: str | Path) -> np.ndarray:
    """Load an audio file as mono float32 at SAMPLE_RATE.

    The full recording is returned. Use split_windows() to cut it into
    fixed 1-second windows.
    """
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    except Exception as error:
        raise ValueError(
            f"Could not decode audio file: {path.name}"
        ) from error

    audio = np.asarray(audio, dtype=np.float32)

    if audio.size == 0:
        raise ValueError("The audio file contains no usable audio.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("The audio contains invalid numerical values.")

    return audio


def validate_audio_duration(
    audio: np.ndarray,
    min_seconds: float = MIN_AUDIO_SECONDS,
) -> float:
    """Return duration in seconds, rejecting recordings that are too short."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError("Expected mono audio with a single dimension.")

    duration = audio.size / SAMPLE_RATE
    if duration < min_seconds:
        raise ValueError(
            f"Audio file is too short ({duration:.2f} seconds). "
            f"Please provide at least {min_seconds:g} second of audio."
        )
    return duration


def fix_length(
    audio: np.ndarray,
    length: int = WINDOW_SAMPLES,
) -> np.ndarray:
    """Return exactly `length` samples: centre-crop if long, zero-pad if short."""
    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim != 1:
        raise ValueError("Expected mono audio with a single dimension.")

    if audio.size == length:
        return audio

    if audio.size > length:
        start = (audio.size - length) // 2
        return audio[start:start + length]

    padding = length - audio.size
    return np.pad(audio, (0, padding), mode="constant")


def split_windows(
    audio: np.ndarray,
    length: int = WINDOW_SAMPLES,
) -> np.ndarray:
    """Split a recording into non-overlapping 1-second windows.

    A short final window is zero-padded. Returns shape (n_windows, length).
    """
    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim != 1:
        raise ValueError("Expected mono audio with a single dimension.")

    if audio.size == 0:
        raise ValueError("Cannot split an empty audio signal.")

    windows: list[np.ndarray] = []

    for start in range(0, audio.size, length):
        window = audio[start:start + length]
        if window.size < length:
            window = np.pad(window, (0, length - window.size), mode="constant")
        windows.append(window)

    return np.stack(windows)


def extract_mel_spectrogram(audio: np.ndarray) -> np.ndarray:
    """Return log-mel (dB) for one 1-second window: (N_MELS, MEL_FRAMES).

    The input is centre-cropped or zero-padded to exactly one window.
    """
    window = fix_length(audio, WINDOW_SAMPLES)
    mel = librosa.feature.melspectrogram(
        y=window,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )
    mel_db = np.asarray(
        librosa.power_to_db(mel, ref=1.0, top_db=None),
        dtype=np.float32,
    )

    if mel_db.shape != (N_MELS, MEL_FRAMES):
        raise ValueError(
            "Unexpected mel spectrogram shape: "
            f"{mel_db.shape} vs {(N_MELS, MEL_FRAMES)}"
        )

    if not np.all(np.isfinite(mel_db)):
        raise ValueError("Log-mel spectrogram produced invalid values.")

    return mel_db


def extract_window_features(window: np.ndarray) -> np.ndarray:
    """Return the 128-value feature vector for one 1-second window."""
    mel_db = extract_mel_spectrogram(window)
    vector = np.concatenate([
        np.mean(mel_db, axis=1),
        np.std(mel_db, axis=1),
    ]).astype(np.float32)

    if vector.shape != (len(FEATURE_NAMES),):
        raise ValueError(
            "Feature vector shape does not match FEATURE_NAMES: "
            f"{vector.shape} vs {len(FEATURE_NAMES)}"
        )

    if not np.all(np.isfinite(vector)):
        raise ValueError("Feature extraction produced invalid values.")

    return vector


def extract_feature_vectors(audio: np.ndarray) -> np.ndarray:
    """Return one 128-value feature vector per 1-second window.

    Shape is (n_windows, len(FEATURE_NAMES)). Use this for training and
    window-level evaluation.
    """
    windows = split_windows(audio)
    return np.stack([extract_window_features(window) for window in windows])


def extract_feature_vector(audio: np.ndarray) -> np.ndarray:
    """Return one fixed-order vector per recording for single-vector scoring.

    It is the mean of the 1-second window vectors. Window-level callers can use
    extract_feature_vectors() directly.
    """
    vectors = extract_feature_vectors(audio)
    return np.mean(vectors, axis=0).astype(np.float32)


def summarize_audio(audio: np.ndarray) -> dict:
    """Return the human-readable summary used by the frontend.

    These numbers are for display only; the model consumes the log-mel window
    features above. The keys are kept stable because static/script.js reads
    them directly.
    """
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError("Expected mono audio with a single dimension.")
    if audio.size == 0:
        raise ValueError("The audio file contains no usable audio.")

    magnitude = np.abs(librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH))
    rms = librosa.feature.rms(S=magnitude, frame_length=N_FFT)[0]
    centroid = librosa.feature.spectral_centroid(
        S=magnitude, sr=SAMPLE_RATE
    )[0]
    bandwidth = librosa.feature.spectral_bandwidth(
        S=magnitude, sr=SAMPLE_RATE
    )[0]
    rolloff = librosa.feature.spectral_rolloff(
        S=magnitude, sr=SAMPLE_RATE
    )[0]
    zero_crossing = librosa.feature.zero_crossing_rate(
        audio, frame_length=N_FFT, hop_length=HOP_LENGTH
    )[0]
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel, ref=1.0, top_db=None)
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=N_MFCC)

    features = {
        "duration_seconds": round(audio.size / SAMPLE_RATE, 3),
        "sample_rate": SAMPLE_RATE,
        "rms_mean": float(np.mean(rms)),
        "rms_std": float(np.std(rms)),
        "spectral_centroid_mean": float(np.mean(centroid)),
        "spectral_bandwidth_mean": float(np.mean(bandwidth)),
        "spectral_rolloff_mean": float(np.mean(rolloff)),
        "zero_crossing_rate_mean": float(np.mean(zero_crossing)),
    }

    for index in range(N_MFCC):
        features[f"mfcc_{index + 1}_mean"] = float(np.mean(mfcc[index]))

    if not all(np.isfinite(value) for value in features.values()):
        raise ValueError("Feature extraction produced invalid values.")

    return features


def extract_audio_features(file_path: str | Path) -> dict:
    """Load a file and return the frontend summary."""
    return summarize_audio(load_audio(file_path))


def get_feature_schema() -> dict:
    """Return the serializable description of the preprocessing contract."""
    return {
        "version": 2,
        "feature_type": "log_mel_band_mean_std",
        "sample_rate": SAMPLE_RATE,
        "window_seconds": WINDOW_SECONDS,
        "window_samples": WINDOW_SAMPLES,
        "min_audio_seconds": MIN_AUDIO_SECONDS,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "n_mels": N_MELS,
        "mel_frames": MEL_FRAMES,
        "mel_shape": [N_MELS, MEL_FRAMES],
        "feature_count": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
    }
