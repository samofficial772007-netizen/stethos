"""Regression tests for the canonical audio feature contract."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from app.audio_features import (
    CLIP_SAMPLES,
    FEATURE_NAMES,
    MEL_FRAMES,
    N_MELS,
    SAMPLE_RATE,
    extract_audio_features,
    extract_feature_vector,
    extract_mel_spectrogram,
    fix_length,
    get_feature_schema,
    load_audio,
    split_windows,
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

    def test_fix_length_trims_and_pads(self) -> None:
        long_audio = np.ones(CLIP_SAMPLES + 500, dtype=np.float32)
        self.assertEqual(fix_length(long_audio).shape, (CLIP_SAMPLES,))

        short_audio = np.ones(500, dtype=np.float32)
        padded = fix_length(short_audio)
        self.assertEqual(padded.shape, (CLIP_SAMPLES,))
        self.assertEqual(float(padded[-1]), 0.0)

    def test_split_windows(self) -> None:
        audio = np.zeros(CLIP_SAMPLES * 2, dtype=np.float32)
        windows = split_windows(audio)
        self.assertEqual(windows.shape, (2, CLIP_SAMPLES))

    def test_feature_vector_contract(self) -> None:
        vector = extract_feature_vector(load_audio(FIXTURE))
        self.assertEqual(len(FEATURE_NAMES), 110)
        self.assertEqual(vector.shape, (len(FEATURE_NAMES),))
        self.assertEqual(vector.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(vector)))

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
        self.assertEqual(schema["feature_names"], FEATURE_NAMES)
        self.assertEqual(schema["mel_shape"], [N_MELS, MEL_FRAMES])
        self.assertEqual(schema["sample_rate"], SAMPLE_RATE)


if __name__ == "__main__":
    unittest.main()
