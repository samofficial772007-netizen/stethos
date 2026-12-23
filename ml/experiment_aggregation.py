r"""Evaluate different window-to-file aggregation strategies on saved models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.audio_features import extract_feature_vector, load_audio, split_windows  # noqa: E402
from app.model import load_model  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--test-dir", type=Path, required=True)
    p.add_argument("--max-files", type=int, default=200)
    return p.parse_args()


def label_of(path: Path):
    n = path.name.lower()
    if "anomaly" in n:
        return 1
    if "normal" in n:
        return 0
    return None


def main():
    args = parse_args()
    model = load_model(args.model)
    if model is None:
        print("model failed to load")
        return 1

    files = sorted(args.test_dir.rglob("*.wav"))
    normals = [p for p in files if label_of(p) == 0][: args.max_files // 2]
    anomalies = [p for p in files if label_of(p) == 1][: args.max_files // 2]

    y_true, windows = [], []
    for label, group in ((0, normals), (1, anomalies)):
        for path in group:
            audio = load_audio(path)
            scores = model.model.decision_function(
                np.stack([extract_feature_vector(w) for w in split_windows(audio)])
            )
            y_true.append(label)
            windows.append(scores)

    y_true = np.array(y_true)
    aggregations = {
        "mean": lambda s: np.mean(s),
        "min": lambda s: np.min(s),
        "p10": lambda s: np.percentile(s, 10),
        "p25": lambda s: np.percentile(s, 25),
        "p75": lambda s: np.percentile(s, 75),
        "max": lambda s: np.max(s),
        "mean_min": lambda s: 0.5 * np.mean(s) + 0.5 * np.min(s),
    }

    print(f"model: {args.model}  files: {len(y_true)}")
    for name, fn in aggregations.items():
        scores = np.array([fn(s) for s in windows])
        auc = roc_auc_score(y_true, -scores)
        print(f"  {name:8s} AUC={auc:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
