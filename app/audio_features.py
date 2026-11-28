"""Canonical audio preprocessing and feature extraction for Stethos.

Training and inference must use exactly the same pipeline. Every model input
comes from:

    load_audio() -> fix_length() -> extract_feature_vector()

If those steps change, the saved model must be retrained. The feature order in
FEATURE_NAMES is part of the model contract; never reorder it.
"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

# Canonical audio format. The public dataset is 16 kHz, so the API uses the
# same rate to avoid a train/serve mismatch.
SAMPLE_RATE = 16_000
CLIP_SECONDS = 5.0
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)

# Spectrogram settings.
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 64
N_MFCC = 13
MEL_FRAMES = 1 + CLIP_SAMPLES // HOP_LENGTH  # 157 frames for a 5-second clip

# Fixed feature order. This list is serialized with the model artifact.
# Existing names must keep their order; new features are appended at the end.
FEATURE_NAMES: list[str] = [
    "rms_mean",
    "rms_std",
    "spectral_centroid_mean",
    "spectral_centroid_std",
    "spectral_bandwidth_mean",
    "spectral_bandwidth_std",
    "spectral_rolloff_mean",
    "spectral_rolloff_std",
    "zero_crossing_rate_mean",
    "zero_crossing_rate_std",
    "spectral_flatness_mean",
    "spectral_flatness_std",
]
FEATURE_NAMES += [f"mfcc_{index}_mean" for index in range(1, N_MFCC + 1)]
FEATURE_NAMES += [f"mfcc_{index}_std" for index in range(1, N_MFCC + 1)]
FEATURE_NAMES += [f"mfcc_delta_{index}_mean" for index in range(1, N_MFCC + 1)]

# v2 additions: richer temporal/spectral statistics for better anomaly separation.
FEATURE_NAMES += ["rms_p10", "rms_p90", "crest_factor"]
FEATURE_NAMES += [f"mfcc_delta_{index}_std" for index in range(1, N_MFCC + 1)]
FEATURE_NAMES += [f"mfcc_delta2_{index}_mean" for index in range(1, N_MFCC + 1)]
FEATURE_NAMES += [f"spectral_contrast_{index}_mean" for index in range(1, 8)]
FEATURE_NAMES += [f"spectral_contrast_{index}_std" for index in range(1, 8)]
FEATURE_NAMES += [f"mel_band_{index}_mean" for index in range(1, 9)]
FEATURE_NAMES += [f"mel_band_{index}_std" for index in range(1, 9)]


def load_audio(file_path: str | Path) -> np.ndarray:
    """Load an audio file as mono float32 at SAMPLE_RATE.

    The full recording is returned. Use fix_length() for inference or
    split_windows() for training.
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


def fix_length(
    audio: np.ndarray,
    length: int = CLIP_SAMPLES,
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
    length: int = CLIP_SAMPLES,
) -> np.ndarray:
    """Split a recording into non-overlapping fixed-length windows.

    A short final window is zero-padded. Returns shape (n_windows, length).
    """
    audio = np.asarray(audio, dtype=np.float32)

    if audio.size == 0:
        raise ValueError("Cannot split an empty audio signal.")

    windows: list[np.ndarray] = []

    for start in range(0, audio.size, length):
        window = audio[start:start + length]
        if window.size < length:
            window = np.pad(window, (0, length - window.size), mode="constant")
        windows.append(window)

    return np.stack(windows)


def _compute_feature_arrays(audio: np.ndarray) -> dict[str, np.ndarray]:
    """Compute frame-level acoustic arrays for one fixed-length clip.

    The STFT is computed once and reused by every spectral feature. Calling
    each librosa function with `y=` would recompute it four or five times.
    """
    stft = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
    magnitude = np.abs(stft)
    power = magnitude ** 2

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
    flatness = librosa.feature.spectral_flatness(S=magnitude)[0]

    mel = librosa.feature.melspectrogram(
        S=power, sr=SAMPLE_RATE, n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel)
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=N_MFCC)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    contrast = librosa.feature.spectral_contrast(S=magnitude, sr=SAMPLE_RATE)

    mel_band_edges = np.linspace(0, N_MELS, 9, dtype=int)
    mel_bands = np.stack([
        np.mean(mel_db[start:end], axis=0)
        for start, end in zip(mel_band_edges[:-1], mel_band_edges[1:])
    ])

    return {
        "rms": rms,
        "spectral_centroid": centroid,
        "spectral_bandwidth": bandwidth,
        "spectral_rolloff": rolloff,
        "zero_crossing_rate": zero_crossing,
        "spectral_flatness": flatness,
        "mfcc": mfcc,
        "mfcc_delta": mfcc_delta,
        "mfcc_delta2": mfcc_delta2,
        "contrast": contrast,
        "mel_bands": mel_bands,
    }


def extract_feature_vector(audio: np.ndarray) -> np.ndarray:
    """Return the fixed-order float32 vector consumed by the ML model."""
    clip = fix_length(audio)
    arrays = _compute_feature_arrays(clip)

    values: list[float] = []

    for name in (
        "rms",
        "spectral_centroid",
        "spectral_bandwidth",
        "spectral_rolloff",
        "zero_crossing_rate",
        "spectral_flatness",
    ):
        values.append(float(np.mean(arrays[name])))
        values.append(float(np.std(arrays[name])))

    values.extend(float(np.mean(row)) for row in arrays["mfcc"])
    values.extend(float(np.std(row)) for row in arrays["mfcc"])
    values.extend(float(np.mean(row)) for row in arrays["mfcc_delta"])

    # v2 additions (appended to preserve existing feature order).
    rms = arrays["rms"]
    values.append(float(np.percentile(rms, 10)))
    values.append(float(np.percentile(rms, 90)))
    peak = float(np.max(np.abs(clip)))
    rms_total = float(np.sqrt(np.mean(np.square(clip))) + 1e-12)
    values.append(peak / rms_total)

    values.extend(float(np.std(row)) for row in arrays["mfcc_delta"])
    values.extend(float(np.mean(row)) for row in arrays["mfcc_delta2"])
    values.extend(float(np.mean(row)) for row in arrays["contrast"])
    values.extend(float(np.std(row)) for row in arrays["contrast"])
    values.extend(float(np.mean(row)) for row in arrays["mel_bands"])
    values.extend(float(np.std(row)) for row in arrays["mel_bands"])

    vector = np.asarray(values, dtype=np.float32)

    if vector.shape != (len(FEATURE_NAMES),):
        raise ValueError(
            "Feature vector shape does not match FEATURE_NAMES: "
            f"{vector.shape} vs {len(FEATURE_NAMES)}"
        )

    if not np.all(np.isfinite(vector)):
        raise ValueError("Feature extraction produced invalid values.")

    return vector


def summarize_audio(audio: np.ndarray) -> dict:
    """Return the human-readable summary used by the frontend.

    The keys are kept stable because static/script.js reads them directly.
    """
    audio = np.asarray(audio, dtype=np.float32)
    clip = fix_length(audio)
    arrays = _compute_feature_arrays(clip)

    features = {
        "duration_seconds": round(audio.size / SAMPLE_RATE, 3),
        "sample_rate": SAMPLE_RATE,
        "rms_mean": float(np.mean(arrays["rms"])),
        "rms_std": float(np.std(arrays["rms"])),
        "spectral_centroid_mean": float(np.mean(arrays["spectral_centroid"])),
        "spectral_bandwidth_mean": float(np.mean(arrays["spectral_bandwidth"])),
        "spectral_rolloff_mean": float(np.mean(arrays["spectral_rolloff"])),
        "zero_crossing_rate_mean": float(
            np.mean(arrays["zero_crossing_rate"])
        ),
    }

    for index in range(N_MFCC):
        features[f"mfcc_{index + 1}_mean"] = float(
            np.mean(arrays["mfcc"][index])
        )

    if not all(np.isfinite(value) for value in features.values()):
        raise ValueError("Feature extraction produced invalid values.")

    return features


def extract_audio_features(file_path: str | Path) -> dict:
    """Load a file and return the frontend summary."""
    return summarize_audio(load_audio(file_path))


def extract_mel_spectrogram(audio: np.ndarray) -> np.ndarray:
    """Return a fixed-shape log-mel spectrogram: (N_MELS, MEL_FRAMES)."""
    clip = fix_length(audio)
    mel = librosa.feature.melspectrogram(
        y=clip,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )
    mel_db = np.asarray(librosa.power_to_db(mel, ref=np.max), dtype=np.float32)

    if mel_db.shape != (N_MELS, MEL_FRAMES):
        raise ValueError(
            "Unexpected mel spectrogram shape: "
            f"{mel_db.shape} vs {(N_MELS, MEL_FRAMES)}"
        )

    return mel_db


def get_feature_schema() -> dict:
    """Return the serializable description of the preprocessing contract."""
    return {
        "version": 1,
        "sample_rate": SAMPLE_RATE,
        "clip_seconds": CLIP_SECONDS,
        "clip_samples": CLIP_SAMPLES,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "n_mels": N_MELS,
        "n_mfcc": N_MFCC,
        "mel_frames": MEL_FRAMES,
        "mel_shape": [N_MELS, MEL_FRAMES],
        "feature_names": FEATURE_NAMES,
    }
