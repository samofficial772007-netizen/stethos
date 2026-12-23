r"""Train a normal-only Isolation Forest on 1-second log-mel features.

Expected data layout:

    data/normal/*.wav       healthy machine recordings (only normal sounds)

Example (from the repository root):

    .\.venv\Scripts\python.exe ml\train.py
    .\.venv\Scripts\python.exe ml\train.py --max-files 200 --output models\fan_smoke.joblib
    .\.venv\Scripts\python.exe ml\train.py --normal-dir D:\samples\fan\train

Only normal clips are used for training. A small held-out slice of the normal
files calibrates the anomaly threshold out-of-sample so the threshold is not
fitted to the same scores the model was trained on.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest

BASE_DIR = Path(__file__).resolve().parent.parent

# Allow `python ml/train.py` from the repository root.
sys.path.insert(0, str(BASE_DIR))

from app.audio_features import (  # noqa: E402
    FEATURE_NAMES,
    extract_feature_vector,
    get_feature_schema,
    load_audio,
    validate_audio_duration,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a normal-only Isolation Forest on log-mel features."
    )
    parser.add_argument(
        "--normal-dir",
        type=Path,
        default=Path("data/normal"),
        help="Folder with healthy WAV recordings (default: data/normal).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/fan_isolation_forest.joblib"),
        help="Where to save the trained model artifact.",
    )
    parser.add_argument(
        "--machine",
        default="fan",
        help="Machine name stored in the artifact (default: fan).",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=200,
        help="Number of trees in the Isolation Forest (default: 200).",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Use only a random subset of normal files for a quick run.",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.1,
        help="Fraction of normal files held out to calibrate the threshold.",
    )
    parser.add_argument(
        "--threshold-percentile",
        type=float,
        default=1.0,
        help="Percent of normal validation scores allowed below the threshold.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    """Resolve relative paths against the repository root."""
    return path if path.is_absolute() else BASE_DIR / path


def find_wavs(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() == ".wav"
    )


def extract_file_features(path: Path) -> np.ndarray:
    """Extract one 128-value vector per recording (mean of 1-second windows)."""
    audio = load_audio(path)
    validate_audio_duration(audio)
    return extract_feature_vector(audio)


def format_duration(seconds: float) -> str:
    minutes, remaining = divmod(int(seconds), 60)
    return f"{minutes}m {remaining:02d}s"


def load_feature_matrix(paths: list[Path], label: str) -> tuple[np.ndarray, int]:
    vectors: list[np.ndarray] = []
    skipped = 0
    started = time.perf_counter()

    for index, path in enumerate(paths, start=1):
        try:
            vectors.append(extract_file_features(path))
        except Exception as error:
            skipped += 1
            print(f"  skip {path.name}: {error}", file=sys.stderr)

        if index % 100 == 0 or index == len(paths):
            elapsed = time.perf_counter() - started
            rate = index / elapsed if elapsed > 0 else 0.0
            remaining = (len(paths) - index) / rate if rate > 0 else 0.0
            print(
                f"  {label} {index}/{len(paths)} files "
                f"({elapsed:.1f}s elapsed, ~{format_duration(remaining)} left)"
            )

    if not vectors:
        raise ValueError(f"No usable WAV files found for {label}.")

    return np.stack(vectors).astype(np.float32), skipped


def main() -> int:
    args = parse_args()
    normal_dir = resolve_path(args.normal_dir)
    output = resolve_path(args.output)

    files = find_wavs(normal_dir)
    if not files:
        print(
            f"ERROR: no WAV files found under {normal_dir}\n"
            "Put healthy machine recordings in data/normal, or pass --normal-dir.",
            file=sys.stderr,
        )
        return 1

    if args.max_files is not None and len(files) > args.max_files:
        if args.max_files < 1:
            print("ERROR: --max-files must be at least 1.", file=sys.stderr)
            return 1
        rng = np.random.default_rng(args.seed)
        indices = sorted(
            rng.choice(len(files), size=args.max_files, replace=False).tolist()
        )
        files = [files[index] for index in indices]

    if len(files) < 2:
        print("ERROR: need at least 2 normal WAV files to train.", file=sys.stderr)
        return 1

    # Hold out normal files for threshold calibration. Using training scores
    # alone makes the threshold too strict and produces many false alarms.
    fit_files = files
    calibration_files: list[Path] = []
    if args.validation_fraction > 0 and len(files) >= 5:
        n_calibration = max(1, int(round(len(files) * args.validation_fraction)))
        n_calibration = min(n_calibration, len(files) - 1)
        rng = np.random.default_rng(args.seed)
        permutation = rng.permutation(len(files))
        calibration_set = set(permutation[:n_calibration].tolist())
        fit_files = [path for i, path in enumerate(files) if i not in calibration_set]
        calibration_files = [path for i, path in enumerate(files) if i in calibration_set]

    print(f"normal data: {normal_dir}")
    print(f"normal files:{len(files)}")
    print(f"fit files:   {len(fit_files)}")
    print(f"cal files:   {len(calibration_files)}")
    print()

    started = time.perf_counter()
    try:
        x_fit, skipped_fit = load_feature_matrix(fit_files, "features")
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    if calibration_files:
        try:
            x_cal, skipped_cal = load_feature_matrix(calibration_files, "calibration")
            calibration_source = "held-out normal files"
        except ValueError as error:
            print(f"WARNING: {error} Using training scores instead.", file=sys.stderr)
            x_cal = x_fit
            skipped_cal = 0
            calibration_source = "in-sample training files"
    else:
        x_cal = x_fit
        skipped_cal = 0
        calibration_source = "in-sample training files"

    print()
    print(f"feature matrix: {x_fit.shape[0]} clips x {x_fit.shape[1]} features")

    model = IsolationForest(
        n_estimators=args.n_estimators,
        max_samples="auto",
        contamination="auto",
        random_state=args.seed,
        n_jobs=-1,
    )
    model.fit(x_fit)

    fit_scores = model.decision_function(x_fit)
    calibration_scores = model.decision_function(x_cal)

    threshold = float(np.percentile(calibration_scores, args.threshold_percentile))
    median_score = float(np.median(calibration_scores))
    high_score = float(np.percentile(calibration_scores, 95))
    low_score = threshold
    if high_score <= low_score:
        high_score = max(median_score, low_score + 1e-6)

    print()
    print(f"calibration source: {calibration_source}")
    print(f"fit score mean:     {float(np.mean(fit_scores)):.6f}")
    print(
        "calibration range:  "
        f"low={low_score:.6f} median={median_score:.6f} high={high_score:.6f}"
    )
    print(
        f"threshold (p{args.threshold_percentile:g}): {threshold:.6f} "
        "(scores below this are flagged as unusual)"
    )

    artifact = {
        "model": model,
        "model_type": "IsolationForest",
        "machine_type": args.machine,
        "feature_names": FEATURE_NAMES,
        "schema": get_feature_schema(),
        "threshold": threshold,
        "calibration": {
            "low": low_score,
            "median": median_score,
            "high": high_score,
        },
        "training": {
            "normal_dir": str(normal_dir),
            "files": len(files),
            "fit_files": len(fit_files),
            "calibration_files": len(calibration_files),
            "fit_samples": int(x_fit.shape[0]),
            "features": int(x_fit.shape[1]),
            "feature_aggregation": "mean_of_1s_logmel_windows",
            "skipped_fit_files": skipped_fit,
            "skipped_calibration_files": skipped_cal,
            "calibration_source": calibration_source,
            "threshold_percentile": args.threshold_percentile,
            "validation_fraction": args.validation_fraction,
            "n_estimators": args.n_estimators,
            "seed": args.seed,
        },
        "evaluation": {},
        "sklearn_version": sklearn.__version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output)

    training_path = output.with_suffix(".training.json")
    training_path.write_text(
        json.dumps(artifact["training"], indent=2),
        encoding="utf-8",
    )

    schema_path = output.parent / "feature_schema.json"
    schema_path.write_text(
        json.dumps(get_feature_schema(), indent=2),
        encoding="utf-8",
    )

    print()
    print(f"saved model:    {output}")
    print(f"saved training: {training_path}")
    print(f"saved schema:   {schema_path}")
    print(f"total time:     {format_duration(time.perf_counter() - started)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
