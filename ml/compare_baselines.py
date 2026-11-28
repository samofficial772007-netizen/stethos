r"""Quick comparison of lightweight anomaly baselines on the fan dataset.

Usage:
  .\.venv\Scripts\python.exe ml\compare_baselines.py --data-dir D:\samples\fan --max-train-files 500 --max-test-files 200
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.audio_features import extract_feature_vector, load_audio, split_windows  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path(r"D:\samples\fan"))
    p.add_argument("--max-train-files", type=int, default=500)
    p.add_argument("--max-test-files", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def label_of(path: Path):
    n = path.name.lower()
    if "anomaly" in n:
        return 1
    if "normal" in n:
        return 0
    return None


def find_wavs(folder: Path):
    return sorted(folder.rglob("*.wav")) if folder.is_dir() else []


def balanced_subset(files, limit):
    if limit is None or len(files) <= limit:
        return files
    normals = [p for p in files if label_of(p) == 0]
    anomalies = [p for p in files if label_of(p) == 1]
    half = limit // 2
    return sorted(normals[:half] + anomalies[: limit - half])


def extract_windows(path: Path):
    audio = load_audio(path)
    return np.stack([extract_feature_vector(w) for w in split_windows(audio)])


def load_split(files, desc):
    vectors, labels, file_labels, file_scores_idx = [], [], [], []
    start = time.perf_counter()
    for i, path in enumerate(files, 1):
        label = label_of(path)
        if label is None:
            continue
        try:
            w = extract_windows(path)
        except Exception as e:
            print(f"  skip {path.name}: {e}")
            continue
        start_idx = len(vectors)
        for v in w:
            vectors.append(v)
            labels.append(label)
        file_labels.append(label)
        file_scores_idx.append((start_idx, len(vectors)))
        if i % 100 == 0 or i == len(files):
            print(f"  {desc} {i}/{len(files)} ({time.perf_counter()-start:.1f}s)")
    return np.stack(vectors), np.array(labels), np.array(file_labels), file_scores_idx


class PCAReconstruction:
    def __init__(self, n_components=0.95, seed=42):
        self.pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=n_components, random_state=seed)),
        ])
        self.threshold = None

    def fit(self, X):
        self.pipe.fit(X)
        scores = self.decision_function(X)
        self.threshold = float(np.percentile(scores, 1.0))
        return self

    def decision_function(self, X):
        Xs = self.pipe.named_steps["scaler"].transform(X)
        recon = self.pipe.named_steps["pca"].inverse_transform(self.pipe.named_steps["pca"].transform(Xs))
        # higher = more normal, like sklearn decision_function
        err = np.mean((Xs - recon) ** 2, axis=1)
        return -err


def evaluate(name, model, x_train, file_labels, file_scores_idx, x_test, fit=True):
    t0 = time.perf_counter()
    if fit:
        model.fit(x_train)
    train_scores = model.decision_function(x_train)
    threshold = float(np.percentile(train_scores, 1.0))

    # file-level scores
    all_scores = model.decision_function(x_test)
    y_true, y_score = [], []
    for label, (a, b) in zip(file_labels, file_scores_idx):
        y_true.append(label)
        y_score.append(float(np.mean(all_scores[a:b])))
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    y_pred = (y_score < threshold).astype(int)
    auc = float(roc_auc_score(y_true, -y_score)) if len(np.unique(y_true)) > 1 else None
    metrics = {
        "name": name,
        "roc_auc": auc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "cm": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "normal_mean": float(np.mean(y_score[y_true == 0])),
        "anomaly_mean": float(np.mean(y_score[y_true == 1])),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    return metrics


def main():
    args = parse_args()
    train_dir = args.data_dir / "train"
    test_dir = args.data_dir / "test"
    train_files = [p for p in find_wavs(train_dir) if label_of(p) != 1][: args.max_train_files]
    test_files = balanced_subset(find_wavs(test_dir), args.max_test_files)

    print(f"train files: {len(train_files)}")
    print(f"test files:  {len(test_files)}")

    x_train, _, _, _ = load_split(train_files, "train")
    x_test, _, file_labels, file_idx = load_split(test_files, "test")
    print(f"train shape: {x_train.shape}, test shape: {x_test.shape}")

    models = [
        ("IsolationForest+Scaler", Pipeline([("scaler", StandardScaler()), ("model", IsolationForest(n_estimators=200, contamination="auto", random_state=args.seed, n_jobs=-1))])),
        ("OneClassSVM+Scaler", Pipeline([("scaler", StandardScaler()), ("model", OneClassSVM(kernel="rbf", nu=0.05, gamma="scale"))])),
        ("LOF+Scaler(novelty)", Pipeline([("scaler", StandardScaler()), ("model", LocalOutlierFactor(n_neighbors=35, novelty=True))])),
        ("PCA-Reconstruction", PCAReconstruction(n_components=0.95, seed=args.seed)),
    ]

    results = []
    for name, model in models:
        print(f"\n== {name} ==")
        try:
            m = evaluate(name, model, x_train, file_labels, file_idx, x_test)
            results.append(m)
            print(f"  AUC={m['roc_auc']:.4f} acc={m['accuracy']:.4f} P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} cm={m['cm']} time={m['seconds']}s")
            print(f"  normal_mean={m['normal_mean']:.6f} anomaly_mean={m['anomaly_mean']:.6f}")
        except Exception as e:
            print(f"  FAILED: {e}")

    print("\n== summary ==")
    for r in sorted(results, key=lambda x: (x["roc_auc"] or 0), reverse=True):
        print(f"{r['name']:24s} AUC={r['roc_auc']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f} {r['cm']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
