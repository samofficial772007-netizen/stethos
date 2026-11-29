r"""Quick experiment: scaling variants and score ensembles for anomaly detection."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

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


def vecs(path: Path):
    audio = load_audio(path)
    return np.stack([extract_feature_vector(w) for w in split_windows(audio)])


def load_split(files, desc):
    vectors, labels, idx = [], [], []
    start = time.perf_counter()
    for i, path in enumerate(files, 1):
        label = label_of(path)
        if label is None:
            continue
        w = vecs(path)
        a = len(vectors)
        vectors.extend(w)
        labels.append(label)
        idx.append((a, len(vectors)))
        if i % 100 == 0 or i == len(files):
            print(f"  {desc} {i}/{len(files)} ({time.perf_counter()-start:.1f}s)")
    return np.stack(vectors), np.array(labels), idx


class PCARecon:
    def __init__(self, scaler, n_components=0.95, seed=42):
        self.scaler = scaler
        self.pca = PCA(n_components=n_components, random_state=seed)

    def fit(self, X):
        Xs = self.scaler.fit_transform(X)
        self.pca.fit(Xs)
        return self

    def decision_function(self, X):
        Xs = self.scaler.transform(X)
        r = self.pca.inverse_transform(self.pca.transform(Xs))
        return -np.mean((Xs - r) ** 2, axis=1)


class LOFModel:
    def __init__(self, n_neighbors=35):
        self.pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True)),
        ])

    def fit(self, X):
        self.pipe.fit(X)
        return self

    def decision_function(self, X):
        return self.pipe.decision_function(X)


class Ensemble:
    def __init__(self, models, weights=None):
        self.models = models
        self.weights = weights or [1.0] * len(models)

    def fit(self, X):
        for m in self.models:
            m.fit(X)
        return self

    def decision_function(self, X):
        scores = [m.decision_function(X) for m in self.models]
        # rank-normalize each score then weighted average
        ranks = []
        for s in scores:
            order = np.argsort(np.argsort(s))
            ranks.append(order / max(1, len(s) - 1))
        return np.average(ranks, axis=0, weights=self.weights)


def evaluate(name, model, xtr, xte, file_labels, file_idx, fit=True):
    t0 = time.perf_counter()
    if fit:
        model.fit(xtr)
    th = float(np.percentile(model.decision_function(xtr), 1.0))
    scores = model.decision_function(xte)
    y_true, y_score = [], []
    for label, (a, b) in zip(file_labels, file_idx):
        y_true.append(label)
        y_score.append(float(np.mean(scores[a:b])))
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    y_pred = (y_score < th).astype(int)
    auc = float(roc_auc_score(y_true, -y_score)) if len(np.unique(y_true)) > 1 else None
    return {
        "name": name,
        "auc": auc,
        "acc": float(accuracy_score(y_true, y_pred)),
        "p": float(precision_score(y_true, y_pred, zero_division=0)),
        "r": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "cm": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "sec": round(time.perf_counter() - t0, 1),
    }


def main():
    args = parse_args()
    train_files = [p for p in find_wavs(args.data_dir / "train") if label_of(p) != 1][: args.max_train_files]
    test_files = balanced_subset(find_wavs(args.data_dir / "test"), args.max_test_files)
    print(f"machine: {args.data_dir.name} train={len(train_files)} test={len(test_files)}")

    xtr, _, _ = load_split(train_files, "train")
    xte, yfile, idx = load_split(test_files, "test")

    candidates = [
        ("PCA-Standard-0.95", lambda: PCARecon(StandardScaler(), 0.95, args.seed)),
        ("PCA-Robust-0.95", lambda: PCARecon(RobustScaler(), 0.95, args.seed)),
        ("PCA-Standard-0.99", lambda: PCARecon(StandardScaler(), 0.99, args.seed)),
        ("PCA-Standard-32", lambda: PCARecon(StandardScaler(), 32, args.seed)),
        ("LOF-35", lambda: LOFModel(35)),
        ("LOF-15", lambda: LOFModel(15)),
        ("Ensemble PCA+LOF", lambda: Ensemble([PCARecon(StandardScaler(), 0.95, args.seed), LOFModel(35)], [1.0, 1.0])),
    ]

    results = []
    for name, factory in candidates:
        print(f"\n== {name} ==")
        try:
            r = evaluate(name, factory(), xtr, xte, yfile, idx)
            results.append(r)
            print(f"  AUC={r['auc']:.4f} acc={r['acc']:.4f} P={r['p']:.4f} R={r['r']:.4f} F1={r['f1']:.4f} cm={r['cm']} {r['sec']}s")
        except Exception as e:
            print(f"  FAILED: {e}")

    print("\n== summary ==")
    for r in sorted(results, key=lambda x: (x["auc"] or 0), reverse=True):
        print(f"{r['name']:22s} AUC={r['auc']:.4f} R={r['r']:.4f} F1={r['f1']:.4f}")


if __name__ == "__main__":
    raise SystemExit(main())
