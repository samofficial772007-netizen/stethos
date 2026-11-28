# Stethos — Machine Acoustic Anomaly Detection

Stethos is a software project in development that aims to identify unusual patterns in machine sounds using audio processing and machine learning.

## Current Progress

- HTML, CSS and JavaScript frontend
- FastAPI backend
- Health-check endpoint
- WAV upload endpoint with real acoustic feature extraction
- Measurements displayed in the frontend
- Interactive API documentation

## Technology Stack

- **Frontend:** HTML, CSS, JavaScript
- **Backend:** Python, FastAPI
- **Audio processing:** Librosa, NumPy
- **Machine learning:** Scikit-learn Isolation Forest (planned)
- **Database:** SQLite (planned)

## API Endpoints

| Method | Path           | Description                                              |
| ------ | -------------- | -------------------------------------------------------- |
| GET    | `/`            | Frontend                                                 |
| GET    | `/api/health`  | Health check                                             |
| POST   | `/api/analyze` | Upload a WAV file and extract acoustic features          |

`/api/analyze` returns duration, sample rate, RMS, spectral centroid/bandwidth/rolloff, zero-crossing rate and 13 MFCC means.

## Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/samofficial772007-netizen/stethos.git
   cd stethos
   ```

2. Create and activate a Python virtual environment.

   On Windows:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the project dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the backend:

   ```bash
   python -m uvicorn app.main:app --reload
   ```

5. Open the application:

   - Frontend: http://127.0.0.1:8000
   - Health check: http://127.0.0.1:8000/api/health
   - API documentation: http://127.0.0.1:8000/docs

Microphone recordings are converted to WAV in the browser before upload, so the backend only needs to handle WAV files.

## Roadmap

- [x] Verify WAV audio uploads
- [x] Extract acoustic features from recordings
- [ ] Build and evaluate an anomaly-detection model
- [ ] Connect model predictions to the frontend
- [ ] Store analysis history

## Project Status

**Working prototype.** The backend extracts real acoustic measurements from uploaded audio. No trained fault-detection model is connected yet, so the app does not diagnose machine faults.

## Disclaimer

Stethos is a development project and is not currently a validated industrial safety or predictive-maintenance system.
