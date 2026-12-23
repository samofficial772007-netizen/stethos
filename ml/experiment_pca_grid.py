r"""Compare PCA reconstruction configurations on one reproducible fan subset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.audio_features import extract_feature_vector, load_audio, split_windows  # noqa: E402
from app.baselines import PCAReconstructionModel  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(r"D:\samples\fan"))
    parser.add_argument("--max-train-files", type=int, default=500)
    parser.add_argument("--max-test-files", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def label_of(path: Path) -> int | None:
    name = path.name.lower()
    if "anomaly" in name:
        return 1
    if "normal" in name:
        return 0
    return None


def collect(files: list[Path]) -> tuple[list[np.ndarray], list[int]]:
    vectors: list[np.ndarray] = []
    labels: list[int] = []
    for path in files:
        label = label_of(path)
        if label is None:
            continue
        try:
            audio = load_audio(path)
            windows = split_windows(audio)
            vectors.append(
                np.stack([extract_feature_vector(window) for window in windows])
            )
            labels.append(label)
        except Exception as error:
            print(f"  skip {path.name}: {error}", file=sys.stderr)
    return vectors, labels


def main() -> int:
    args = parse_args()
    train_files = sorted((args.data_dir / "train").rglob("*.wav"))
    train_files = [path for path in train_files if label_of(path) == 0]
    train_files = train_files[: args.max_train_files]

    test_files = sorted((args.data_dir / "test").rglob("*.wav"))
    normals = [path for path in test_files if label_of(path) == 0]
    anomalies = [path for path in test_files if label_of(path) == 1]
    half = args.max_test_files // 2
    test_files = normals[:half] + anomalies[: args.max_test_files - half]

    train_windows, _ = collect(train_files)
    test_windows, test_labels = collect(test_files)
    if not train_windows or not test_windows:
        print("ERROR: insufficient usable WAV files.", file=sys.stderr)
        return 1

    x_train = np.vstack(train_windows)
    x_test_windows = np.vstack(test_windows)
    test_offsets: list[tuple[int, int]] = []
    offset = 0
    for windows in test_windows:
        test_offsets.append((offset, offset + len(windows)))
        offset += len(windows)

    print(f"train windows: {x_train.shape}")
    print(f"test files: {len(test_labels)}")

    results: list[tuple[float, str, str, float, float]] = []
    for scaler in ("standard", "robust"):
        for components in (0.90, 0.95, 0.99, 32):
            model = PCAReconstructionModel(
                n_components=components,
                seed=args.seed,
                scaler=scaler,
            )
            model.fit(x_train)
            train_scores = model.decision_function(x_train)
            threshold = float(np.percentile(train_scores, 1.0))
            window_scores = model.decision_function(x_test_windows)
            file_scores = np.array([
                np.mean(window_scores[start:end])
                for start, end in test_offsets
            ])
            auc = float(roc_auc_score(test_labels, -file_scores))
            y_pred = (file_scores < threshold).astype(int)
            recall = float(np.mean(
                y_pred[np.asarray(test_labels) == 1] == 1
            ))
            name = f"{scaler}/components={components}"
            results.append((auc, name, scaler, recall, threshold))
            print(
                f"{name:28s} AUC={auc:.4f} recall={recall:.4f}"
            )

    results.sort(reverse=True)
    print("\nbest:")
    for auc, name, _, recall, _ in results[:3]:
        print(f"  {name}: AUC={auc:.4f}, recall={recall:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
