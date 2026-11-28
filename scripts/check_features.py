r"""Inspect the canonical Stethos feature contract for one audio file.

Usage (from the repository root):

    .\.venv\Scripts\python.exe scripts\check_features.py tests\fixtures\sample_motor.wav
    .\.venv\Scripts\python.exe scripts\check_features.py path\to\clip.wav --save-mel out\mel.npy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Allow `python scripts/check_features.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.audio_features import (  # noqa: E402
    FEATURE_NAMES,
    SAMPLE_RATE,
    extract_feature_vector,
    extract_mel_spectrogram,
    get_feature_schema,
    load_audio,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Print the feature vector and mel shape for an audio file."
    )
    parser.add_argument("audio_file", type=Path)
    parser.add_argument(
        "--save-mel",
        type=Path,
        default=None,
        help="Optional path to save the mel spectrogram as a .npy file.",
    )
    args = parser.parse_args()

    try:
        audio = load_audio(args.audio_file)
        vector = extract_feature_vector(audio)
        mel = extract_mel_spectrogram(audio)
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(f"file:      {args.audio_file}")
    print(f"duration:  {audio.size / SAMPLE_RATE:.2f} s")
    print(f"vector:    shape={vector.shape} dtype={vector.dtype}")
    print()
    print("feature values (fixed order):")

    for name, value in zip(FEATURE_NAMES, vector):
        print(f"  {name:28s} {value: .6f}")

    print()
    print(
        f"mel:       shape={mel.shape} "
        f"min={mel.min():.2f} dB max={mel.max():.2f} dB"
    )

    if args.save_mel is not None:
        args.save_mel.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_mel, mel)
        print(f"saved mel: {args.save_mel}")

    print()
    print("schema:")
    print(json.dumps(get_feature_schema(), indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
