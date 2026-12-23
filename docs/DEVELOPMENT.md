# STETHOS Development Guide

This document describes how the current STETHOS prototype works, how to run it, and what its limits are.

## What STETHOS is right now

STETHOS is a local prototype for **acoustic anomaly screening**. It:

1. accepts a WAV upload (or browser recording converted to WAV),
2. validates the file and rejects empty, corrupt, or shorter-than-1-second clips,
3. extracts 1-second log-mel features with librosa,
4. runs a normal-only Isolation Forest and returns a **Normal / Unusual** verdict with an anomaly score,
5. stores analysis history and alerts in SQLite,
6. shows verdict, anomaly score, history, and alerts in a simple FastAPI + static frontend UI.

It is **not** a certified diagnostic system.

## Architecture

```text
Browser (static/index.html/script.js/style.css)
  -> POST /api/analyze (WAV upload)
FastAPI (app/main.py)
  -> audio_features.py: validate/decode -> 1-second windows -> 128 log-mel features
  -> model.py: IsolationForest decision_function -> anomaly score + Normal/Unusual verdict
  -> database.py: SQLite analyses + alerts
  -> JSON response + /api/history + /api/alerts
```

## Key files

- `app/audio_features.py` — canonical audio contract, validation, log-mel feature extraction, display-only acoustic summary.
- `app/model.py` — loads joblib artifacts, validates feature order, computes anomaly score/verdict.
- `app/database.py` — SQLite persistence for analyses and alerts.
- `app/main.py` — FastAPI endpoints and request flow.
- `ml/train.py` — current training script (128-feature Isolation Forest on normal clips only).
- `ml/evaluate.py` — threshold selection, evaluation metrics, threshold sweep, fresh-clip check.
- `ml/train_baseline.py`, `ml/experiment_*.py` — legacy 110-feature PCA baseline/experiment scripts kept for reference.
- `scripts/check_features.py` — prints a clip's 128-feature vector, window count, and mel shape.
- `static/` — frontend UI.
- `tests/` — feature, model, API, training, and evaluation tests.

## Audio/feature contract (v2)

- Sample rate: **16,000 Hz** mono (librosa resamples on load)
- Minimum clip length: **1 second** (`MIN_AUDIO_SECONDS = 1.0`), shorter clips are rejected with HTTP 400
- Window: **1 second** (`WINDOW_SECONDS = 1.0`, `WINDOW_SAMPLES = 16,000`), non-overlapping; a short final window is zero-padded
- Mel settings: `n_fft=1024`, `hop_length=512`, `n_mels=64`, 32 frames per 1-second window
- Feature vector: **128 float32 features** in fixed `FEATURE_NAMES` order:
  - `logmel_band_01_mean` … `logmel_band_64_mean`
  - `logmel_band_01_std` … `logmel_band_64_std`
- Clip-level vector: mean of the per-window feature vectors.

Train and serve both use: `load_audio -> validate_audio_duration -> split_windows -> extract_window_features`.

The saved model artifact stores `FEATURE_NAMES` and schema; `app/model.py` raises an error if the artifact feature order does not match the current pipeline.

## Model and evaluation

- Model: `IsolationForest(n_estimators=200, random_state=42)` trained on normal clips only (`data/normal`).
- 10% of normal files are held out by default to calibrate the initial score range/threshold.
- Evaluation (`ml/evaluate.py`):
  - scores `data/test_normal` and `data/test_faulty`;
  - selects threshold from normal test scores for a target false-positive rate (default 1%);
  - updates the artifact `threshold`, `calibration.low`, and `evaluation`;
  - checks the same threshold on separate `data/fresh_normal` and `data/fresh_faulty`;
  - writes `models/fan_isolation_forest.metrics.json`.

Direction conventions:

- Isolation Forest `decision_function`: higher = more normal; lower = more anomalous.
- API `anomaly_score = -decision_function`: **higher = more unusual**.
- API `threshold = -artifact_threshold`: clip is `Unusual` when `anomaly_score > threshold`.
- `verdict` is `Normal` or `Unusual`; `status` mirrors `verdict` for storage/backward compatibility.
- `health_score` remains in the API response for compatibility but is not displayed by the current UI.
- `is_anomaly` is a boolean.

Saved artifact includes model, feature names, schema, threshold, calibration, training metadata, and evaluation metadata. `models/` is gitignored; reproduce via `ml/train.py` and `ml/evaluate.py`.

At startup the app scans `models/*.joblib` and builds a registry keyed by `machine_type`. Incompatible legacy artifacts are logged and skipped. The API accepts an optional `machine` form field; if omitted it defaults to `fan` when available. `GET /api/health` lists loaded machines and evaluation metadata.

## Measured results for the current fan artifact

See `README.md` and `models/fan_isolation_forest.metrics.json` for the full tables. Current summary:

- Training: 3000 normal files, 2700 fit / 300 calibration, 0 skipped, 128 features.
- Test (240 normal + 240 faulty): ROC-AUC **0.5089**, accuracy 0.504, precision 0.625, recall **0.021**, F1 0.040, FPR 0.0125, confusion matrix `[[237, 3], [235, 5]]`.
- Fresh held-out (60 normal + 60 faulty): ROC-AUC **0.5639**, accuracy 0.508, precision 0.667, recall **0.033**, F1 0.063, FPR 0.0167, confusion matrix `[[59, 1], [58, 2]]`.
- Saved anomaly threshold: `0.132136` (1% target FPR; actual test FPR 1.25%).

**The detector is still near random and experimental.** Do not present it as a validated fault detector; do not invent fault-type labels.

## Setup (Windows PowerShell)

```powershell
cd D:\stehos
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-dev.txt  # optional, for tests/dev
```

## Run tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Expected: 40 tests pass.

## Prepare data

Expected local layout (gitignored):

```text
data/normal/          # normal training WAVs (3000 local clips)
data/test_normal/     # normal evaluation clips (240)
data/test_faulty/     # faulty evaluation clips (240)
data/fresh_normal/    # extra normal clips not used for threshold selection (60)
data/fresh_faulty/    # extra faulty clips not used for threshold selection (60)
```

For the local workflow these were staged from `D:\samples\fan`.

## Train and evaluate

Full fan model (defaults: `--normal-dir data/normal`, `--output models/fan_isolation_forest.joblib`):

```powershell
.\.venv\Scripts\python.exe ml\train.py
```

Quick smoke run:

```powershell
.\.venv\Scripts\python.exe ml\train.py --max-files 60 --output "$env:TEMP\opencode\fan_train_smoke.joblib"
```

Outputs:
- `models/fan_isolation_forest.joblib`
- `models/fan_isolation_forest.training.json`
- `models/feature_schema.json`

Evaluate and select the threshold:

```powershell
.\.venv\Scripts\python.exe ml\evaluate.py
```

Useful options: `--target-fpr 0.05`, `--model <path>`, `--test-normal-dir`, `--test-faulty-dir`, `--fresh-normal-dir`, `--fresh-faulty-dir`, `--output <metrics.json>`, `--no-save-model`.

Optional feature inspection:

```powershell
.\.venv\Scripts\python.exe scripts\check_features.py tests\fixtures\sample_motor.wav
```

## Run API/frontend

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`.

If port 8000 is stuck:
```powershell
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*uvicorn*app.main:app*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
```

## API endpoints

- `GET /api/health` — service status, loaded machines/models, evaluation metadata.
- `GET /api/ready` — database + model readiness probe.
- `POST /api/analyze` — multipart form `file=@audio.wav` and optional `machine`; returns features + verdict/anomaly score; saves history; creates an alert on `Unusual`.
- `GET /api/history?limit=20` — recent analyses (newest first), including `status` (verdict) and `anomaly_score`.
- `GET /api/alerts?limit=20&unacknowledged_only=false` — alerts.
- `POST /api/alerts/{id}/acknowledge` — acknowledge an alert.

## Environment variables

- `STETHOS_MODEL_PATH` — override model artifact path (single-model mode).
- `STETHOS_MODEL_DIR` — directory scanned for `*.joblib` artifacts per machine.
- `STETHOS_DB_PATH` — override SQLite DB path (useful for tests/containers).

## Database

SQLite defaults to `stethos.db` in the repo root (ignored by git).

Tables:
- `analyses`: id, created_at, filename, size_bytes, duration_seconds, machine_type, health_score, status, anomaly_score, model_name, features_json, analysis_json. New rows store `Normal` / `Unusual` / `Unknown` in `status`.
- `alerts`: id, analysis_id, created_at, level, message, acknowledged.

## Dataset/license notes

Local dataset is staged from `D:\samples\fan`; folder naming resembles DCASE/MIMII-style data. **Confirm the exact license before publishing**. Original MIMII is CC BY-SA 4.0; MIMII DG/DUE is CC BY-NC-SA 4.0 (non-commercial).

Do not commit raw dataset, SQLite databases, or generated model binaries.
