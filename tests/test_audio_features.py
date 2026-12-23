"""Regression tests for the canonical audio and log-mel feature contract."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from app.audio_features import (
    FEATURE_NAMES,
    MEL_FRAMES,
    N_MELS,
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    WINDOW_SECONDS,
    extract_audio_features,
    extract_feature_vector,
    extract_feature_vectors,
    extract_mel_spectrogram,
    extract_window_features,
    fix_length,
    get_feature_schema,
    load_audio,
    split_windows,
    validate_audio_duration,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sample_motor.wav"


class AudioFeatureTests(unittest.TestCase):
    def test_fixture_exists(self) -> None:
        self.assertTrue(FIXTURE.is_file(), f"Missing fixture: {FIXTURE}")

    def test_load_audio(self) -> None:
        audio = load_audio(FIXTURE)
        self.assertEqual(audio.ndim, 1)
        self.assertEqual(audio.dtype, np.float32)
        self.assertGreater(audio.size, 0)
        self.assertTrue(np.all(np.isfinite(audio)))

    def test_validate_audio_duration(self) -> None:
        self.assertEqual(validate_audio_duration(np.zeros(SAMPLE_RATE, dtype=np.float32)), 1.0)
        with self.assertRaisesRegex(ValueError, "too short"):
            validate_audio_duration(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))

    def test_fix_length_trims_and_pads(self) -> None:
        long_audio = np.ones(WINDOW_SAMPLES + 500, dtype=np.float32)
        self.assertEqual(fix_length(long_audio).shape, (WINDOW_SAMPLES,))

        short_audio = np.ones(500, dtype=np.float32)
        padded = fix_length(short_audio)
        self.assertEqual(padded.shape, (WINDOW_SAMPLES,))
        self.assertEqual(float(padded[-1]), 0.0)

    def test_split_windows_are_one_second(self) -> None:
        self.assertEqual(WINDOW_SAMPLES, 16_000)
        self.assertEqual(WINDOW_SECONDS, 1.0)

        audio = np.ones(WINDOW_SAMPLES * 2 + 500, dtype=np.float32)
        windows = split_windows(audio)
        self.assertEqual(windows.shape, (3, WINDOW_SAMPLES))
        self.assertEqual(float(windows[-1, -1]), 0.0)

        exact = split_windows(np.zeros(WINDOW_SAMPLES * 2, dtype=np.float32))
        self.assertEqual(exact.shape, (2, WINDOW_SAMPLES))

    def test_feature_vector_contract(self) -> None:
        vector = extract_feature_vector(load_audio(FIXTURE))
        self.assertEqual(len(FEATURE_NAMES), 128)
        self.assertEqual(vector.shape, (len(FEATURE_NAMES),))
        self.assertEqual(vector.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(vector)))

    def test_feature_vectors_have_one_row_per_window(self) -> None:
        audio = load_audio(FIXTURE)
        vectors = extract_feature_vectors(audio)
        expected_windows = (audio.size + WINDOW_SAMPLES - 1) // WINDOW_SAMPLES
        self.assertEqual(vectors.shape, (expected_windows, len(FEATURE_NAMES)))
        np.testing.assert_allclose(
            extract_feature_vector(audio),
            vectors.mean(axis=0),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_log_mel_is_computed_per_one_second_window(self) -> None:
        t = np.arange(WINDOW_SAMPLES, dtype=np.float32) / SAMPLE_RATE
        tone = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        mel = extract_mel_spectrogram(tone)
        self.assertEqual(mel.shape, (N_MELS, MEL_FRAMES))
        self.assertTrue(np.all(np.isfinite(mel)))

        tone_features = extract_window_features(tone)
        silence_features = extract_window_features(np.zeros(WINDOW_SAMPLES, dtype=np.float32))
        self.assertEqual(tone_features.shape, (len(FEATURE_NAMES),))
        self.assertFalse(np.allclose(tone_features, silence_features))

    def test_mel_shape(self) -> None:
        mel = extract_mel_spectrogram(load_audio(FIXTURE))
        self.assertEqual(mel.shape, (N_MELS, MEL_FRAMES))
        self.assertTrue(np.all(np.isfinite(mel)))

    def test_summary_keys_are_stable(self) -> None:
        features = extract_audio_features(FIXTURE)
        expected = {
            "duration_seconds",
            "sample_rate",
            "rms_mean",
            "rms_std",
            "spectral_centroid_mean",
            "spectral_bandwidth_mean",
            "spectral_rolloff_mean",
            "zero_crossing_rate_mean",
        }
        expected.update(f"mfcc_{index}_mean" for index in range(1, 14))
        self.assertEqual(set(features), expected)
        self.assertEqual(features["sample_rate"], SAMPLE_RATE)
        self.assertTrue(all(np.isfinite(value) for value in features.values()))

    def test_schema_matches_vector(self) -> None:
        schema = get_feature_schema()
        self.assertEqual(schema["version"], 2)
        self.assertEqual(schema["feature_type"], "log_mel_band_mean_std")
        self.assertEqual(schema["feature_names"], FEATURE_NAMES)
        self.assertEqual(schema["feature_count"], len(FEATURE_NAMES))
        self.assertEqual(schema["mel_shape"], [N_MELS, MEL_FRAMES])
        self.assertEqual(schema["window_seconds"], WINDOW_SECONDS)
        self.assertEqual(schema["window_samples"], WINDOW_SAMPLES)
        self.assertEqual(schema["sample_rate"], SAMPLE_RATE)


if __name__ == "__main__":
    unittest.main()
