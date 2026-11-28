import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.audio_features import (
    extract_feature_vector,
    load_audio,
    summarize_audio,
)
from app.database import (
    acknowledge_alert,
    create_alert,
    init_db,
    list_alerts,
    list_analyses,
    save_analysis,
)
from app.model import load_model

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Prepare the database and load the model once at startup."""
    init_db()
    try:
        app.state.model = load_model()
    except Exception:
        logger.exception(
            "Could not load the anomaly model; running without a health verdict."
        )
        app.state.model = None
    yield


app = FastAPI(title="Stethos API", lifespan=lifespan)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health(request: Request):
    model = getattr(request.app.state, "model", None)
    return {
        "status": "ok",
        "project": "Stethos",
        "model_loaded": model is not None,
        "machine_type": model.machine_type if model is not None else None,
    }


def _analyze_upload(audio_bytes: bytes, filename: str, model) -> dict:
    """Decode, extract features, predict, and persist one upload.

    Runs in a worker thread so the event loop stays responsive during the
    CPU-heavy librosa work.
    """
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = Path(temp_file.name)

        try:
            audio = load_audio(temp_path)
            features = summarize_audio(audio)
            vector = extract_feature_vector(audio)
        except Exception as error:
            logger.warning("Audio decode failed for %s: %s", filename, error)
            raise HTTPException(
                status_code=400,
                detail=(
                    "Could not analyze this audio file. "
                    "Please upload a valid WAV recording."
                ),
            ) from error
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    if model is not None:
        analysis = model.predict(vector)
    else:
        analysis = {
            "available": False,
            "status": "unknown",
            "note": (
                "No trained model is installed yet. "
                "Only acoustic measurements are available."
            ),
        }

    record_id = None
    try:
        record_id = save_analysis(
            filename=filename,
            size_bytes=len(audio_bytes),
            duration_seconds=float(features["duration_seconds"]),
            machine_type=analysis.get("machine_type"),
            health_score=analysis.get("health_score"),
            status=str(analysis.get("status", "unknown")),
            anomaly_score=analysis.get("anomaly_score"),
            model_name=analysis.get("model"),
            features=features,
            analysis=analysis,
        )

        if analysis.get("status") == "abnormal":
            create_alert(
                analysis_id=record_id,
                level="critical",
                message=(
                    f"Abnormal sound detected in {filename} "
                    f"(health {analysis.get('health_score', 0)}/100)."
                ),
            )
    except Exception:
        logger.exception("Could not save analysis history.")

    return {
        "id": record_id,
        "filename": filename,
        "size_bytes": len(audio_bytes),
        "features": features,
        "analysis": analysis,
    }


@app.post("/api/analyze")
async def analyze_audio(request: Request, file: UploadFile = File(...)):
    """Extract features and run the anomaly model on an uploaded WAV file."""
    if not file.filename or not file.filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a WAV audio file.",
        )

    audio_bytes = await file.read()

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio file is empty.")

    if len(audio_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Audio file must be 10 MB or smaller.",
        )

    model = getattr(request.app.state, "model", None)

    return await run_in_threadpool(
        _analyze_upload,
        audio_bytes,
        file.filename,
        model,
    )


@app.get("/api/history")
def history(limit: int = 20):
    """Return the most recent analyses, newest first."""
    limit = max(1, min(limit, 100))
    return {"items": list_analyses(limit)}


@app.get("/api/alerts")
def alerts(limit: int = 20, unacknowledged_only: bool = False):
    """Return generated alerts, optionally only unacknowledged ones."""
    limit = max(1, min(limit, 100))
    return {"items": list_alerts(limit, unacknowledged_only)}


@app.post("/api/alerts/{alert_id}/acknowledge")
def acknowledge(alert_id: int):
    if not acknowledge_alert(alert_id):
        raise HTTPException(status_code=404, detail="Alert not found.")
    return {"acknowledged": True}
