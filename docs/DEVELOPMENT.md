# STETHOS Development Guide

This document describes how the current STETHOS prototype works, how to run it, and what its limits are.

## What STETHOS is right now

STETHOS is a local prototype for **acoustic anomaly screening**. It:

1. accepts a WAV upload (or browser recording converted to WAV),
2. extracts a fixed set of acoustic features with librosa,
3. runs a baseline anomaly model trained on normal machine sounds,
4. stores analysis history and abnormal alerts in SQLite,
5. shows the result in a simple FastAPI + static frontend UI.

It is **not** a certified diagnostic system.

## Architecture

```text
Browser (static/index.html/script.js/style.css)
  -> POST /api/analyze (WAV)
FastAPI (app/main.py)
  -> audio_features.py: decode/resample/clip -> 51 features
  -> model.py: IsolationForest(+Scaler) score -> health/verdict
  -> database.py: SQLite analyses + alerts
  -> JSON response + /api/history + /api/alerts
```

## Key files

- `app/audio_features.py` - canonical audio contract and feature extraction.
- `app/model.py` - loads joblib artifact, validates feature order, predicts status/health.
- `app/database.py` - SQLite persistence for analyses and alerts.
- `app/main.py` - FastAPI endpoints and request flow.
- `ml/train_baseline.py` - trains/evaluates baseline model from `D:\samples`.
- `static/` - frontend UI.
- `tests/` - feature and API tests.

## Audio/feature contract

- Sample rate: **16,000 Hz** mono
- Clip length: **5 seconds** (`CLIP_SAMPLES = 80,000`), padded/cropped
- Frame: `n_fft=2048`, `hop_length=512`
- Feature vector: **110 float32 features** in fixed `FEATURE_NAMES` order
- Future model input: log-mel spectrogram shape **(64, 157)**

Train and serve must both use the same path: `load_audio -> fix_length/split_windows -> extract_feature_vector`.

## Model

Baseline: `PCAReconstructionModel` (`RobustScaler` + PCA, reconstruction error) trained on normal machine clips. One artifact per machine type.

- Decision score: higher = more normal, lower = more anomalous (negative reconstruction error).
- Threshold: 1st percentile of normal training window scores.
- Health score: linear map from calibration low (0) to high (100), clipped.
- Status:
  - `abnormal` if score < threshold
  - `watch` if not abnormal but health < 40
  - `healthy` otherwise

Saved artifact includes model, feature names, threshold, calibration, training/eval metadata. `models/` is gitignored; reproduce via training script.

At startup the app scans `models/*.joblib` and builds a registry keyed by `machine_type`. The API accepts an optional `machine` form field; if omitted it defaults to `fan` when available. `GET /api/health` lists the loaded machines.

## Current limitation

The model is still **experimental**. Quick comparison showed fan PCA reconstruction around AUC 0.60, bearing around 0.56, and gearbox below 0.50 (near/under random). Do not present any of these as validated fault detectors. Check `models/*.metrics.json` after training for the exact numbers.

## Setup (Windows PowerShell)

```powershell
cd D:\stehos
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# for tests/dev
pip install -r requirements-dev.txt
```

## Run tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Train baseline

Quick smoke:
```powershell
.\.venv\Scripts\python.exe ml\train_baseline.py --data-dir D:\samples\fan --max-train-files 40 --max-test-files 20 --output models\fan_smoke.joblib
```

Full fan model:
```powershell
.\.venv\Scripts\python.exe ml\train_baseline.py --data-dir D:\samples\fan --output models\fan_isolation_forest.joblib
```

Other machines:
```powershell
.\.venv\Scripts\python.exe ml\train_baseline.py --data-dir D:\samples\bearing --machine bearing --output models\bearing_pca.joblib
.\.venv\Scripts\python.exe ml\train_baseline.py --data-dir D:\samples\gearbox --machine gearbox --output models\gearbox_pca.joblib
```

Optional tuning:
```powershell
# use standard scaling instead of robust
... --scaler standard
# change PCA variance target or component count
... --pca-components 0.99
```

Outputs:
- `models/fan_isolation_forest.joblib`
- `models/fan_isolation_forest.metrics.json`
- `models/feature_schema.json`

## Run API/frontend

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000`.

If port 8000 is stuck:
```powershell
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*uvicorn*app.main:app*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
```

## API endpoints

- `GET /api/health` - service status, model loaded, machine type.
- `POST /api/analyze` - multipart form `file=@audio.wav`; returns features + analysis; saves history; creates alert on abnormal.
- `GET /api/history?limit=20` - recent analyses.
- `GET /api/alerts?limit=20&unacknowledged_only=false` - alerts.
- `POST /api/alerts/{id}/acknowledge` - acknowledge alert.

## Baseline experiments

Quick comparisons (500 normal train files, 200 balanced test files) are reproducible with:

```powershell
.\.venv\Scripts\python.exe ml\compare_baselines.py --data-dir D:\samples\fan
.\.venv\Scripts\python.exe ml\experiment_enhance.py --data-dir D:\samples\fan
```

Findings so far:

- More features (110 vs 51) helped fan slightly.
- PCA reconstruction was the best of the simple baselines on fan.
- `RobustScaler` was slightly better than `StandardScaler` on fan quick tests.
- Bearing and gearbox were weaker; gearbox scored below random in the quick test.

These are small, unvalidated experiments. Treat them as hints, not conclusions.

## Environment variables

- `STETHOS_MODEL_PATH` - override model artifact path (single-model mode).
- `STETHOS_MODEL_DIR` - directory scanned for one `*.joblib` artifact per machine.
- `STETHOS_DB_PATH` - override SQLite DB path (useful for tests).

## Database

SQLite file defaults to `stethos.db` in repo root (ignored by git).

Tables:
- `analyses`: id, created_at, filename, size_bytes, duration_seconds, machine_type, health_score, status, anomaly_score, model_name, features_json, analysis_json.
- `alerts`: id, analysis_id, created_at, level, message, acknowledged.

## Dataset/license notes

Local dataset expected at `D:\samples` with machine folders like `fan/train`, `fan/test`. Folder naming resembles DCASE/MIMII-style data. **Confirm exact license before publishing**. Original MIMII is CC BY-SA 4.0; MIMII DG/DUE is CC BY-NC-SA 4.0 (non-commercial).

Do not commit raw dataset or generated model binaries unless license and size policy explicitly allow it.
