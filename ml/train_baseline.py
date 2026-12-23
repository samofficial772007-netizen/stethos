r"""Train and evaluate the Stethos anomaly-detection baseline.

The model is trained on normal sounds only. It learns what "normal" looks like
and flags clips whose feature distribution deviates from that baseline.

Example (quick validation on 300 files):

    .\.venv\Scripts\python.exe ml\train_baseline.py ^
        --data-dir D:\samples\fan --max-train-files 300 --max-test-files 100 ^
        --output models\fan_quick.joblib

Full run:

    .\.venv\Scripts\python.exe ml\train_baseline.py ^
        --data-dir D:\samples\fan --output models\fan_isolation_forest.joblib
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
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

# Allow `python ml/train_baseline.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.audio_features import (  # noqa: E402
    FEATURE_NAMES,
    extract_feature_vector,
    get_feature_schema,
    load_audio,
    split_windows,
)
from app.baselines import PCAReconstructionModel  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a normal-only anomaly baseline on machine sounds."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(r"D:\samples\fan"),
        help="Folder containing train/ and test/ subfolders.",
    )
    parser.add_argument("--machine", default="fan", help="Machine category name.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/fan_isolation_forest.joblib"),
    )
    parser.add_argument(
        "--model-type",
        choices=["pca_reconstruction", "isolation_forest", "lof", "one_class_svm"],
        default="pca_reconstruction",
        help="Baseline model. pca_reconstruction is the current best on fan quick tests.",
    )
    parser.add_argument(
        "--scaler",
        choices=["standard", "robust"],
        default="robust",
        help="Feature scaler for the PCA baseline (robust tested slightly better).",
    )
    parser.add_argument(
        "--pca-components",
        type=float,
        default=0.95,
        help="PCA variance ratio (0-1) or component count when >= 1.",
    )
    parser.add_argument(
        "--max-train-files",
        type=int,
        default=None,
        help="Limit training files for a quick run.",
    )
    parser.add_argument(
        "--max-test-files",
        type=int,
        default=None,
        help="Limit test files for a quick run.",
    )
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument(
        "--threshold-percentile",
        type=float,
        default=1.0,
        help="Percent of normal validation windows allowed below the threshold.",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.1,
        help=(
            "Fraction of normal training files held out to calibrate the "
            "threshold honestly (0 disables)."
        ),
    )
    parser.add_argument(
        "--no-scaler",
        action="store_true",
        help="Disable StandardScaler (not recommended; kept for comparison).",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def label_of(path: Path) -> int | None:
    name = path.name.lower()
    if "anomaly" in name:
        return 1
    if "normal" in name:
        return 0
    return None


def find_wavs(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(folder.rglob("*.wav"))


def balanced_subset(files: list[Path], limit: int | None) -> list[Path]:
    """Keep roughly equal normal/anomaly files when limiting a quick test."""
    if limit is None or len(files) <= limit:
        return files

    normals = [path for path in files if label_of(path) == 0]
    anomalies = [path for path in files if label_of(path) == 1]
    half = limit // 2
    selected = normals[:half] + anomalies[: limit - half]
    return sorted(selected)


def extract_windows(path: Path) -> np.ndarray:
    """Return one feature vector per 5-second window in the recording."""
    audio = load_audio(path)
    windows = split_windows(audio)
    return np.stack([extract_feature_vector(window) for window in windows])


def build_model(args: argparse.Namespace):
    if args.model_type == "pca_reconstruction":
        n_components = args.pca_components
        if n_components >= 1:
            n_components = int(n_components)
        return PCAReconstructionModel(
            n_components=n_components,
            seed=args.seed,
            scaler=args.scaler,
        ), "PCAReconstruction"
    if args.model_type == "isolation_forest":
        forest = IsolationForest(
            n_estimators=args.n_estimators,
            max_samples="auto",
            contamination="auto",
            random_state=args.seed,
            n_jobs=-1,
        )
        if args.no_scaler:
            return forest, "IsolationForest"
        return Pipeline([("scaler", StandardScaler()), ("model", forest)]), "IsolationForest+Scaler"
    if args.model_type == "lof":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", LocalOutlierFactor(n_neighbors=35, novelty=True)),
        ]), "LOF+Scaler"
    if args.model_type == "one_class_svm":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")),
        ]), "OneClassSVM+Scaler"
    raise ValueError(f"Unsupported model type: {args.model_type}")


def format_duration(seconds: float) -> str:
    minutes, remaining = divmod(int(seconds), 60)
    return f"{minutes}m {remaining:02d}s"


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"

    train_files = find_wavs(train_dir)
    train_files = [path for path in train_files if label_of(path) != 1]
    if args.max_train_files is not None:
        train_files = train_files[: args.max_train_files]

    test_files = balanced_subset(find_wavs(test_dir), args.max_test_files)

    if not train_files:
        print(f"ERROR: no training WAV files found under {train_dir}", file=sys.stderr)
        return 1

    # Hold out normal files to calibrate the threshold out-of-sample. Using
    # in-sample training scores makes the threshold too strict and crushes recall.
    calibration_files: list[Path] = []
    fit_files = train_files
    if args.validation_fraction > 0 and len(train_files) >= 20:
        rng = np.random.default_rng(args.seed)
        indices = rng.permutation(len(train_files))
        n_calibration = max(1, int(len(train_files) * args.validation_fraction))
        calibration_set = set(indices[:n_calibration].tolist())
        fit_files = [p for i, p in enumerate(train_files) if i not in calibration_set]
        calibration_files = [p for i, p in enumerate(train_files) if i in calibration_set]

    print(f"machine:    {args.machine}")
    print(f"data:       {data_dir}")
    print(f"train files:{len(train_files)}")
    print(f"fit files:  {len(fit_files)}")
    print(f"cal files:  {len(calibration_files)}")
    print(f"test files: {len(test_files)}")
    print()

    # ---------------------------------------------------------------- training
    started = time.perf_counter()
    train_vectors: list[np.ndarray] = []
    skipped_train = 0

    for index, path in enumerate(fit_files, start=1):
        try:
            train_vectors.append(extract_windows(path))
        except Exception as error:  # corrupt or unreadable file
            skipped_train += 1
            print(f"  skip {path.name}: {error}", file=sys.stderr)

        if index % 100 == 0 or index == len(fit_files):
            elapsed = time.perf_counter() - started
            rate = index / elapsed if elapsed > 0 else 0.0
            remaining = (len(fit_files) - index) / rate if rate > 0 else 0.0
            print(
                f"  features {index}/{len(fit_files)} files "
                f"({elapsed:.1f}s elapsed, ~{format_duration(remaining)} left)"
            )

    if not train_vectors:
        print("ERROR: every training file failed feature extraction.", file=sys.stderr)
        return 1

    x_train = np.vstack(train_vectors)
    print()
    print(f"training matrix: {x_train.shape[0]} windows x {x_train.shape[1]} features")

    calibration_vectors: list[np.ndarray] = []
    for path in calibration_files:
        try:
            calibration_vectors.append(extract_windows(path))
        except Exception as error:
            print(f"  skip calibration {path.name}: {error}", file=sys.stderr)

    model, model_type = build_model(args)
    model.fit(x_train)

    if calibration_vectors:
        x_calibration = np.vstack(calibration_vectors)
        calibration_scores = model.decision_function(x_calibration)
    else:
        x_calibration = x_train
        calibration_scores = model.decision_function(x_train)

    threshold = float(np.percentile(calibration_scores, args.threshold_percentile))
    median_score = float(np.median(calibration_scores))
    high_score = float(np.percentile(calibration_scores, 95))

    if high_score <= threshold:
        high_score = max(median_score, threshold + 1e-6)

    print(
        "calibration score range: "
        f"p01={threshold:.6f} median={median_score:.6f} p95={high_score:.6f}"
    )

    # -------------------------------------------------------------- evaluation
    print()
    print("evaluating on held-out test files...")
    test_started = time.perf_counter()
    y_true: list[int] = []
    y_scores: list[float] = []
    window_true: list[int] = []
    window_scores: list[float] = []
    skipped_test = 0

    for index, path in enumerate(test_files, start=1):
        label = label_of(path)
        if label is None:
            continue

        try:
            windows = extract_windows(path)
        except Exception as error:
            skipped_test += 1
            print(f"  skip {path.name}: {error}", file=sys.stderr)
            continue

        scores = model.decision_function(windows)
        y_true.append(label)
        y_scores.append(float(np.mean(scores)))
        window_true.extend([label] * len(scores))
        window_scores.extend(float(value) for value in scores)

        if index % 100 == 0:
            print(f"  scored {index}/{len(test_files)} test files")

    if not y_true:
        print("ERROR: no labelled test files could be scored.", file=sys.stderr)
        return 1

    y_true_array = np.asarray(y_true)
    y_score_array = np.asarray(y_scores)
    y_pred_array = (y_score_array < threshold).astype(int)

    window_true_array = np.asarray(window_true)
    window_score_array = np.asarray(window_scores)

    def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
        if len(np.unique(labels)) < 2:
            return None
        return float(roc_auc_score(labels, -scores))

    normal_scores = y_score_array[y_true_array == 0]
    anomaly_scores = y_score_array[y_true_array == 1]

    metrics = {
        "roc_auc": safe_auc(y_true_array, y_score_array),
        "accuracy": float(accuracy_score(y_true_array, y_pred_array)),
        "precision": float(
            precision_score(y_true_array, y_pred_array, zero_division=0)
        ),
        "recall": float(recall_score(y_true_array, y_pred_array, zero_division=0)),
        "f1": float(f1_score(y_true_array, y_pred_array, zero_division=0)),
        "confusion_matrix": confusion_matrix(
            y_true_array, y_pred_array, labels=[0, 1]
        ).tolist(),
        "test_files": int(len(y_true_array)),
        "normal_test_files": int(np.sum(y_true_array == 0)),
        "anomaly_test_files": int(np.sum(y_true_array == 1)),
        "threshold": threshold,
        "normal_mean_score": (
            float(np.mean(normal_scores)) if normal_scores.size else None
        ),
        "anomaly_mean_score": (
            float(np.mean(anomaly_scores)) if anomaly_scores.size else None
        ),
        "window_roc_auc": safe_auc(window_true_array, window_score_array),
        "window_count": int(len(window_true_array)),
        "skipped_test_files": skipped_test,
        "evaluation_seconds": round(time.perf_counter() - test_started, 1),
    }

    file_auc = metrics["roc_auc"]
    window_auc = metrics["window_roc_auc"]
    print()
    print("file-level metrics (higher ROC-AUC is better):")
    print(f"  ROC-AUC:   {file_auc:.4f}" if file_auc is not None else "  ROC-AUC:   n/a")
    print(f"  accuracy:  {metrics['accuracy']:.4f}")
    print(f"  precision: {metrics['precision']:.4f}")
    print(f"  recall:    {metrics['recall']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  confusion matrix [[TN, FP], [FN, TP]]: {metrics['confusion_matrix']}")
    print(
        f"  window ROC-AUC: {window_auc:.4f}"
        if window_auc is not None
        else "  window ROC-AUC: n/a"
    )

    # ------------------------------------------------------------------- save
    artifact = {
        "model": model,
        "model_type": model_type,
        "machine_type": args.machine,
        "feature_names": FEATURE_NAMES,
        "schema": get_feature_schema(),
        "threshold": threshold,
        "calibration": {
            "low": threshold,
            "median": median_score,
            "high": high_score,
        },
        "training": {
            "files": len(train_files),
            "fit_files": len(fit_files),
            "calibration_files": len(calibration_files),
            "windows": int(x_train.shape[0]),
            "calibration_windows": int(x_calibration.shape[0]),
            "skipped_files": skipped_train,
            "threshold_percentile": args.threshold_percentile,
            "validation_fraction": args.validation_fraction,
            "n_estimators": args.n_estimators,
            "scaled": not args.no_scaler,
            "model_type": args.model_type,
            "scaler": args.scaler,
            "pca_components": args.pca_components,
            "seed": args.seed,
        },
        "evaluation": metrics,
        "sklearn_version": sklearn.__version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output)

    metrics_path = output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    schema_path = output.parent / "feature_schema.json"
    schema_path.write_text(
        json.dumps(get_feature_schema(), indent=2), encoding="utf-8"
    )

    print()
    print(f"saved model:   {output}")
    print(f"saved metrics: {metrics_path}")
    print(f"saved schema:  {schema_path}")
    print(f"total time:    {format_duration(time.perf_counter() - started)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
