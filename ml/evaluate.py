r"""Evaluate the Isolation Forest on held-out normal and faulty WAV clips.

Expected data layout (created from the local dataset for this prototype):

    data/test_normal/*.wav    normal evaluation clips
    data/test_faulty/*.wav    faulty evaluation clips
    data/fresh_normal/*.wav   extra normal clips (not used for threshold choice)
    data/fresh_faulty/*.wav   extra faulty clips (not used for threshold choice)

The threshold is selected from the normal test scores so that a target fraction
of normal clips would be flagged (default: 1% false alarms). The fresh folders
are scored afterwards with that threshold as a separate check.

Usage (from the repository root):

    .\.venv\Scripts\python.exe ml\evaluate.py
    .\.venv\Scripts\python.exe ml\evaluate.py --target-fpr 0.05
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
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.audio_features import (  # noqa: E402
    FEATURE_NAMES,
    extract_feature_vector,
    load_audio,
    validate_audio_duration,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the Isolation Forest and select a threshold."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/fan_isolation_forest.joblib"),
        help="Trained model artifact (default: models/fan_isolation_forest.joblib).",
    )
    parser.add_argument(
        "--test-normal-dir",
        type=Path,
        default=Path("data/test_normal"),
    )
    parser.add_argument(
        "--test-faulty-dir",
        type=Path,
        default=Path("data/test_faulty"),
    )
    parser.add_argument(
        "--fresh-normal-dir",
        type=Path,
        default=Path("data/fresh_normal"),
        help="Extra normal clips held out from threshold selection.",
    )
    parser.add_argument(
        "--fresh-faulty-dir",
        type=Path,
        default=Path("data/fresh_faulty"),
        help="Extra faulty clips held out from threshold selection.",
    )
    parser.add_argument(
        "--target-fpr",
        type=float,
        default=0.01,
        help=(
            "Fraction of normal evaluation clips allowed below the threshold "
            "(default: 0.01 = 1%% false alarms)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Metrics JSON path (default: <model>.metrics.json).",
    )
    parser.add_argument(
        "--no-save-model",
        action="store_true",
        help="Only write metrics; do not update the artifact threshold/evaluation.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else BASE_DIR / path


def find_wavs(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() == ".wav"
    )


def select_threshold(normal_decision_scores: np.ndarray, target_fpr: float) -> float:
    """Return the decision threshold that leaves ~target_fpr normal scores below it."""
    if not 0.0 < target_fpr < 1.0:
        raise ValueError("target_fpr must be strictly between 0 and 1.")
    scores = np.asarray(normal_decision_scores, dtype=np.float64)
    if scores.size == 0:
        raise ValueError("Cannot select a threshold from zero normal scores.")
    return float(np.percentile(scores, target_fpr * 100.0))


def compute_metrics(
    labels: np.ndarray,
    decision_scores: np.ndarray,
    threshold: float,
) -> dict:
    """Compute binary anomaly metrics; lower decision score means more unusual."""
    labels = np.asarray(labels, dtype=int)
    decision_scores = np.asarray(decision_scores, dtype=np.float64)
    predictions = (decision_scores < threshold).astype(int)

    roc_auc = None
    if len(np.unique(labels)) == 2:
        # Higher = more anomalous, so negate the Isolation Forest decision score.
        roc_auc = float(roc_auc_score(labels, -decision_scores))

    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    true_negative, false_positive = int(matrix[0, 0]), int(matrix[0, 1])
    false_negative, true_positive = int(matrix[1, 0]), int(matrix[1, 1])

    normal_mask = labels == 0
    faulty_mask = labels == 1
    return {
        "files": int(labels.size),
        "normal_files": int(normal_mask.sum()),
        "faulty_files": int(faulty_mask.sum()),
        "roc_auc": roc_auc,
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "false_positive_rate": (
            false_positive / (true_negative + false_positive)
            if (true_negative + false_positive)
            else 0.0
        ),
        "confusion_matrix": [[true_negative, false_positive], [false_negative, true_positive]],
        "normal_mean_anomaly_score": (
            float(np.mean(-decision_scores[normal_mask])) if normal_mask.any() else None
        ),
        "faulty_mean_anomaly_score": (
            float(np.mean(-decision_scores[faulty_mask])) if faulty_mask.any() else None
        ),
    }


def score_paths(paths: list[Path], model, label: str) -> tuple[np.ndarray, int]:
    """Extract features and return Isolation Forest decision scores."""
    scores: list[float] = []
    skipped = 0

    for index, path in enumerate(paths, start=1):
        try:
            audio = load_audio(path)
            validate_audio_duration(audio)
            vector = extract_feature_vector(audio).reshape(1, -1)
            scores.append(float(model.decision_function(vector)[0]))
        except Exception as error:
            skipped += 1
            print(f"  skip {path.name}: {error}", file=sys.stderr)

        if index % 50 == 0 or index == len(paths):
            print(f"  scored {label} {index}/{len(paths)}")

    if not scores:
        raise ValueError(f"No usable WAV files found for {label}.")

    return np.asarray(scores, dtype=np.float64), skipped


def format_duration(seconds: float) -> str:
    minutes, remaining = divmod(int(seconds), 60)
    return f"{minutes}m {remaining:02d}s"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model_path = resolve_path(args.model)
    test_normal_dir = resolve_path(args.test_normal_dir)
    test_faulty_dir = resolve_path(args.test_faulty_dir)
    fresh_normal_dir = resolve_path(args.fresh_normal_dir)
    fresh_faulty_dir = resolve_path(args.fresh_faulty_dir)
    output = (
        resolve_path(args.output)
        if args.output is not None
        else model_path.with_suffix(".metrics.json")
    )

    if not model_path.is_file():
        print(
            f"ERROR: model not found: {model_path}\n"
            "Train it first with: python ml\\train.py",
            file=sys.stderr,
        )
        return 1

    try:
        artifact = joblib.load(model_path)
        if artifact.get("feature_names") != FEATURE_NAMES:
            raise ValueError(
                "Model feature order does not match the current pipeline. Retrain with ml/train.py."
            )
        model = artifact["model"]
    except Exception as error:
        print(f"ERROR: could not load model: {error}", file=sys.stderr)
        return 1

    normal_files = find_wavs(test_normal_dir)
    faulty_files = find_wavs(test_faulty_dir)
    if not normal_files:
        print(f"ERROR: no WAV files found under {test_normal_dir}", file=sys.stderr)
        return 1
    if not faulty_files:
        print(f"ERROR: no WAV files found under {test_faulty_dir}", file=sys.stderr)
        return 1

    started = time.perf_counter()
    print(f"model:          {model_path}")
    print(f"test normal:    {test_normal_dir} ({len(normal_files)} files)")
    print(f"test faulty:    {test_faulty_dir} ({len(faulty_files)} files)")
    print()

    try:
        normal_scores, skipped_normal = score_paths(normal_files, model, "test normal")
        faulty_scores, skipped_faulty = score_paths(faulty_files, model, "test faulty")
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    labels = np.concatenate([
        np.zeros(normal_scores.size, dtype=int),
        np.ones(faulty_scores.size, dtype=int),
    ])
    all_scores = np.concatenate([normal_scores, faulty_scores])

    try:
        threshold = select_threshold(normal_scores, args.target_fpr)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    test_metrics = compute_metrics(labels, all_scores, threshold)
    evaluated_at = datetime.now(timezone.utc).isoformat()

    sweep_targets = sorted(set([
        0.005,
        0.01,
        0.02,
        0.05,
        0.10,
        round(args.target_fpr, 6),
    ]))
    sweep = []
    for target in sweep_targets:
        sweep_threshold = select_threshold(normal_scores, target)
        sweep_metrics = compute_metrics(labels, all_scores, sweep_threshold)
        sweep.append({
            "target_fpr": target,
            "threshold": sweep_threshold,
            "precision": sweep_metrics["precision"],
            "recall": sweep_metrics["recall"],
            "f1": sweep_metrics["f1"],
            "actual_fpr": sweep_metrics["false_positive_rate"],
        })

    print()
    print(
        "ranking quality (threshold-free): "
        f"ROC-AUC = {test_metrics['roc_auc']:.4f}"
        if test_metrics["roc_auc"] is not None
        else "ranking quality: ROC-AUC = n/a"
    )
    print(
        f"chosen threshold: {threshold:.6f} "
        f"(target false-positive rate {args.target_fpr * 100:g}% on test_normal)"
    )
    print(
        "test at threshold: "
        f"accuracy={test_metrics['accuracy']:.3f} "
        f"precision={test_metrics['precision']:.3f} "
        f"recall={test_metrics['recall']:.3f} "
        f"F1={test_metrics['f1']:.3f} "
        f"FPR={test_metrics['false_positive_rate']:.3f}"
    )
    print(
        "confusion matrix [[TN, FP], [FN, TP]]: "
        f"{test_metrics['confusion_matrix']}"
    )
    print("threshold sweep (test set):")
    for row in sweep:
        print(
            f"  target FPR {row['target_fpr'] * 100:5.1f}% -> "
            f"threshold {row['threshold']: .6f} | "
            f"actual FPR {row['actual_fpr'] * 100:5.1f}% | "
            f"recall {row['recall']:.3f} | precision {row['precision']:.3f} | "
            f"F1 {row['f1']:.3f}"
        )

    fresh_metrics = None
    fresh_normal_files = find_wavs(fresh_normal_dir)
    fresh_faulty_files = find_wavs(fresh_faulty_dir)
    if fresh_normal_files and fresh_faulty_files:
        print()
        print(
            f"fresh check:    {len(fresh_normal_files)} normal + "
            f"{len(fresh_faulty_files)} faulty clips"
        )
        try:
            fresh_normal_scores, skipped_fresh_normal = score_paths(
                fresh_normal_files, model, "fresh normal"
            )
            fresh_faulty_scores, skipped_fresh_faulty = score_paths(
                fresh_faulty_files, model, "fresh faulty"
            )
            fresh_labels = np.concatenate([
                np.zeros(fresh_normal_scores.size, dtype=int),
                np.ones(fresh_faulty_scores.size, dtype=int),
            ])
            fresh_all_scores = np.concatenate([
                fresh_normal_scores,
                fresh_faulty_scores,
            ])
            fresh_metrics = compute_metrics(fresh_labels, fresh_all_scores, threshold)
            fresh_metrics["skipped_files"] = {
                "normal": skipped_fresh_normal,
                "faulty": skipped_fresh_faulty,
            }
            print(
                "fresh at same threshold: "
                f"accuracy={fresh_metrics['accuracy']:.3f} "
                f"precision={fresh_metrics['precision']:.3f} "
                f"recall={fresh_metrics['recall']:.3f} "
                f"F1={fresh_metrics['f1']:.3f} "
                f"FPR={fresh_metrics['false_positive_rate']:.3f}"
            )
            print(
                "fresh confusion matrix [[TN, FP], [FN, TP]]: "
                f"{fresh_metrics['confusion_matrix']}"
            )
            if fresh_metrics["roc_auc"] is not None:
                print(f"fresh ROC-AUC: {fresh_metrics['roc_auc']:.4f}")
        except ValueError as error:
            print(f"WARNING: fresh check skipped: {error}", file=sys.stderr)
    else:
        print()
        print(
            "fresh check: skipped "
            f"(missing WAV files in {fresh_normal_dir} or {fresh_faulty_dir})"
        )

    metrics_payload = {
        "model": str(model_path),
        "evaluated_at": evaluated_at,
        "threshold": threshold,
        "threshold_target_fpr": args.target_fpr,
        "threshold_source": "test_normal decision scores (percentile)",
        "test_skipped_files": {
            "normal": skipped_normal,
            "faulty": skipped_faulty,
        },
        "test": test_metrics,
        "fresh": fresh_metrics,
        "sweep": sweep,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    if not args.no_save_model:
        artifact["threshold"] = threshold
        calibration = artifact.setdefault("calibration", {})
        calibration["low"] = threshold
        high = float(calibration.get("high", threshold + 1e-6))
        if high <= threshold:
            high = threshold + 1e-6
        calibration["high"] = high
        artifact["evaluation"] = {
            "roc_auc": test_metrics["roc_auc"],
            "accuracy": test_metrics["accuracy"],
            "precision": test_metrics["precision"],
            "recall": test_metrics["recall"],
            "f1": test_metrics["f1"],
            "confusion_matrix": test_metrics["confusion_matrix"],
            "files": test_metrics["files"],
            "normal_files": test_metrics["normal_files"],
            "faulty_files": test_metrics["faulty_files"],
            "threshold": threshold,
            "target_fpr": args.target_fpr,
            "source": "test_normal + test_faulty",
            "evaluated_at": evaluated_at,
        }
        joblib.dump(artifact, model_path)

    print()
    print(f"saved metrics:  {output}")
    if not args.no_save_model:
        print(f"updated model:  {model_path} (threshold and evaluation metadata)")
    print(f"total time:     {format_duration(time.perf_counter() - started)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
