# Stethos — Machine Acoustic Anomaly Detection

Stethos is a local prototype for machine-sound screening. It extracts acoustic features from WAV audio, runs a baseline anomaly model trained on normal sounds, stores analysis history/alerts in SQLite, and displays results in a simple web UI.

> **Status: experimental prototype.** The current fan baseline model runs end-to-end, but held-out evaluation was weak (ROC-AUC ~0.528, recall ~0.013). Do not treat outputs as validated fault diagnosis.

## Current capabilities

- FastAPI backend + static frontend
- WAV upload and browser recording (converted to WAV client-side)
- Fixed 110-feature acoustic contract (16 kHz mono, 5 s clips)
- One baseline model per machine type (`fan`, `bearing`, `gearbox`) with a UI selector
- PCA-reconstruction baseline training script (`ml/train_baseline.py`)
- Model inference in `/api/analyze` with health score/status
- SQLite history and abnormal alerts
- API docs via FastAPI `/docs`

## API endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Frontend |
| GET | `/api/health` | Service/model status |
| POST | `/api/analyze` | Analyze WAV, return features + model verdict, save history |
| GET | `/api/history?limit=20` | Recent analyses |
| GET | `/api/alerts?limit=20&unacknowledged_only=false` | Alerts |
| POST | `/api/alerts/{id}/acknowledge` | Acknowledge an alert |

## Quick start (Windows PowerShell)

```powershell
cd D:\stehos
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-dev.txt  # optional, for tests/dev
```

Run tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Train the fan baseline (requires dataset at `D:\samples\fan`):

```powershell
.\.venv\Scripts\python.exe ml\train_baseline.py --data-dir D:\samples\fan --output models\fan_isolation_forest.joblib
```

Start the app:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open:

- Frontend: http://127.0.0.1:8000
- Health: http://127.0.0.1:8000/api/health
- Docs: http://127.0.0.1:8000/docs

## Project layout

```text
app/        FastAPI app, feature extraction, model loading, SQLite
ml/         Training/evaluation scripts
static/     Frontend HTML/CSS/JS
tests/      Unit/API tests
docs/       Development notes
models/     Local model artifacts (gitignored)
```

## Model notes

- Baseline: `PCAReconstruction` on 110 acoustic features (summary + delta/std + contrast + mel-band stats), trained on normal clips only.
- Default scaler: `RobustScaler` (quick tests showed a small improvement over standard scaling).
- One model per machine type: the app loads every `models/*.joblib` artifact and lets you pick `fan`, `bearing`, or `gearbox` in the UI/API.
- Anomalies are "unlike normal", not fault-type labels.
- Health score is relative to normal training calibration.
- Current baselines are **experimental**; fan is the strongest so far, bearing/gearbox remain weak. Validate before relying on any result.

## Data/license

The local workflow expects DCASE/MIMII-style folders under `D:\samples`. Confirm the exact dataset license before publishing. Original MIMII: CC BY-SA 4.0; MIMII DG/DUE: CC BY-NC-SA 4.0. Do not commit raw audio or large model binaries.

## Disclaimer

Stethos is a development prototype and is **not** a validated industrial safety or predictive-maintenance system.
