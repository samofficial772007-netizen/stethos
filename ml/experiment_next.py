r"""Quick experiment: nonlinear autoencoder baselines for next jump."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.audio_features import extract_feature_vector, extract_mel_spectrogram, load_audio, split_windows  # noqa: E402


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


def pooled_mel(path: Path):
    audio = load_audio(path)
    windows = split_windows(audio)
    vecs = []
    for w in windows:
        mel = extract_mel_spectrogram(w)  # (64, 157)
        # Pool into 8 time blocks for temporal shape + overall stats.
        blocks = np.array_split(mel, 8, axis=1)
        block_means = np.concatenate([b.mean(axis=1) for b in blocks])  # 512
        block_stds = np.concatenate([b.std(axis=1) for b in blocks])    # 512
        global_mean = mel.mean(axis=1)
        global_std = mel.std(axis=1)
        vecs.append(np.concatenate([global_mean, global_std, block_means, block_stds]).astype(np.float32))
    return np.stack(vecs)


def feature_vecs(path: Path):
    audio = load_audio(path)
    return np.stack([extract_feature_vector(w) for w in split_windows(audio)])


def load_split(files, extractor, desc):
    vectors, file_labels, file_idx = [], [], []
    start = time.perf_counter()
    for i, path in enumerate(files, 1):
        label = label_of(path)
        if label is None:
            continue
        try:
            w = extractor(path)
        except Exception as e:
            print(f"  skip {path.name}: {e}")
            continue
        a = len(vectors)
        for v in w:
            vectors.append(v)
        file_labels.append(label)
        file_idx.append((a, len(vectors)))
        if i % 50 == 0 or i == len(files):
            print(f"  {desc} {i}/{len(files)} ({time.perf_counter()-start:.1f}s)")
    return np.stack(vectors), np.array(file_labels), file_idx


class AE:
    def __init__(self, seed=42, hidden=(128, 32, 128), max_iter=60):
        self.scaler = StandardScaler()
        self.model = MLPRegressor(hidden_layer_sizes=hidden, activation='relu', solver='adam',
                                  learning_rate_init=1e-3, max_iter=max_iter, random_state=seed,
                                  early_stopping=True, validation_fraction=0.1, n_iter_no_change=8,
                                  batch_size=64)

    def fit(self, X):
        Xs = self.scaler.fit_transform(X.astype(np.float32))
        self.model.fit(Xs, Xs)
        return self

    def decision_function(self, X):
        Xs = self.scaler.transform(X.astype(np.float32))
        recon = self.model.predict(Xs)
        err = np.mean((Xs - recon) ** 2, axis=1)
        return -err


def eval_model(name, model, x_train, x_test, file_labels, file_idx):
    t0 = time.perf_counter()
    model.fit(x_train)
    train_scores = model.decision_function(x_train)
    th = float(np.percentile(train_scores, 1.0))
    test_scores = model.decision_function(x_test)
    y_true, y_score = [], []
    for label, (a, b) in zip(file_labels, file_idx):
        y_true.append(label)
        y_score.append(float(np.mean(test_scores[a:b])))
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    y_pred = (y_score < th).astype(int)
    auc = float(roc_auc_score(y_true, -y_score))
    return {
        'name': name, 'auc': auc,
        'acc': float(accuracy_score(y_true, y_pred)),
        'p': float(precision_score(y_true, y_pred, zero_division=0)),
        'r': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'cm': confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        'sec': round(time.perf_counter() - t0, 1),
    }


def main():
    args = parse_args()
    train_files = [p for p in find_wavs(args.data_dir / 'train') if label_of(p) != 1][:args.max_train_files]
    test_files = balanced_subset(find_wavs(args.data_dir / 'test'), args.max_test_files)
    print(f'train={len(train_files)} test={len(test_files)}')

    print('\n[110-feature vectors]')
    xtr, _, _ = load_split(train_files, feature_vecs, 'train')
    xte, yfile, idx = load_split(test_files, feature_vecs, 'test')
    for name, model in [
        ('PCA-110', Pipeline([('scaler', StandardScaler()), ('pca', PCA(n_components=0.95, random_state=args.seed))])),
        ('AE-110', AE(args.seed, (128, 32, 128), 60)),
    ]:
        if name == 'PCA-110':
            # wrap PCA as reconstruction
            class P:
                def __init__(self, pipe): self.pipe=pipe
                def fit(self,X): self.pipe.fit(X); return self
                def decision_function(self,X):
                    Xs=self.pipe.named_steps['scaler'].transform(X)
                    r=self.pipe.named_steps['pca'].inverse_transform(self.pipe.named_steps['pca'].transform(Xs))
                    return -np.mean((Xs-r)**2,axis=1)
            model = P(model)
        r = eval_model(name, model, xtr, xte, yfile, idx)
        print(r)

    print('\n[pooled mel 1152-dim]')
    xtr, _, _ = load_split(train_files, pooled_mel, 'train')
    xte, yfile, idx = load_split(test_files, pooled_mel, 'test')
    for name, model in [
        ('PCA-mel', None),
        ('AE-mel-128-32', AE(args.seed, (128, 32, 128), 50)),
        ('AE-mel-256-64', AE(args.seed, (256, 64, 256), 50)),
    ]:
        if name == 'PCA-mel':
            class P:
                def __init__(self, seed): self.pipe=Pipeline([('scaler',StandardScaler()),('pca',PCA(n_components=0.95,random_state=seed))])
                def fit(self,X): self.pipe.fit(X); return self
                def decision_function(self,X):
                    Xs=self.pipe.named_steps['scaler'].transform(X); r=self.pipe.named_steps['pca'].inverse_transform(self.pipe.named_steps['pca'].transform(Xs)); return -np.mean((Xs-r)**2,axis=1)
            model = P(args.seed)
        r = eval_model(name, model, xtr, xte, yfile, idx)
        print(r)


if __name__ == '__main__':
    raise SystemExit(main())
