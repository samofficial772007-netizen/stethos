r"""Experiment: per-file feature normalization to reduce recording-level shift."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.audio_features import extract_feature_vector, load_audio, split_windows  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path(r"D:\samples\fan"))
    p.add_argument("--max-train-files", type=int, default=500)
    p.add_argument("--max-test-files", type=int, default=200)
    return p.parse_args()


def label_of(path: Path):
    n = path.name.lower()
    if "anomaly" in n:
        return 1
    if "normal" in n:
        return 0
    return None


def windows_for(path: Path):
    audio = load_audio(path)
    return np.stack([extract_feature_vector(w) for w in split_windows(audio)])


def normalize(windows: np.ndarray) -> np.ndarray:
    median = np.median(windows, axis=0)
    q75, q25 = np.percentile(windows, [75, 25], axis=0)
    scale = np.where((q75 - q25) > 1e-6, q75 - q25, 1.0)
    return (windows - median) / scale


def collect(files, normalize_files: bool):
    vectors, labels, idx = [], [], []
    for path in files:
        label = label_of(path)
        if label is None:
            continue
        w = windows_for(path)
        if normalize_files:
            w = normalize(w)
        a = len(vectors)
        vectors.extend(w)
        labels.append(label)
        idx.append((a, len(vectors)))
    return np.stack(vectors), np.array(labels), idx


def main():
    args = parse_args()
    train_files = [p for p in sorted((args.data_dir / "train").rglob("*.wav")) if label_of(p) != 1][: args.max_train_files]
    test_files = sorted((args.data_dir / "test").rglob("*.wav"))
    normals = [p for p in test_files if label_of(p) == 0][: args.max_test_files // 2]
    anomalies = [p for p in test_files if label_of(p) == 1][: args.max_test_files // 2]
    test_files = normals + anomalies

    for normalize_files in (False, True):
        started = time.perf_counter()
        xtr, _, _ = collect(train_files, normalize_files)
        xte, yfile, idx = collect(test_files, normalize_files)

        scaler = RobustScaler()
        xtr_s = scaler.fit_transform(xtr)
        xte_s = scaler.transform(xte)
        pca = PCA(n_components=0.95, random_state=42).fit(xtr_s)

        train_scores = -np.mean((xtr_s - pca.inverse_transform(pca.transform(xtr_s))) ** 2, axis=1)
        threshold = np.percentile(train_scores, 1.0)

        test_scores = -np.mean((xte_s - pca.inverse_transform(pca.transform(xte_s))) ** 2, axis=1)
        y_score = np.array([np.mean(test_scores[a:b]) for a, b in idx])
        y_pred = (y_score < threshold).astype(int)

        auc = roc_auc_score(yfile, -y_score)
        tp = int(np.sum((y_pred == 1) & (yfile == 1)))
        fn = int(np.sum((y_pred == 0) & (yfile == 1)))
        fp = int(np.sum((y_pred == 1) & (yfile == 0)))
        tn = int(np.sum((y_pred == 0) & (yfile == 0)))
        recall = tp / max(1, tp + fn)
        precision = tp / max(1, tp + fp)
        print(
            f"normalize={normalize_files!s:5s} AUC={auc:.4f} "
            f"P={precision:.3f} R={recall:.3f} cm=[[{tn},{fp}],[{fn},{tp}]] "
            f"({time.perf_counter()-started:.0f}s)"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
