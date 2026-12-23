import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware

from app.audio_features import (
    extract_feature_vector,
    load_audio,
    summarize_audio,
    validate_audio_duration,
)
from app.database import (
    acknowledge_alert,
    create_alert,
    init_db,
    list_alerts,
    list_analyses,
    save_analysis,
)
from app.model import load_models

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Prepare the database and load all machine models at startup."""
    init_db()
    try:
        app.state.models = load_models()
    except Exception:
        logger.exception(
            "Could not load anomaly models; running without health verdicts."
        )
        app.state.models = {}
    yield


app = FastAPI(title="Stethos API", lifespan=lifespan)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(self)"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com; "
            "media-src 'self' blob:; "
            "connect-src 'self'; "
            "img-src 'self' data:"
        )
        return response


app.add_middleware(SecurityHeadersMiddleware)


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health(request: Request):
    models = getattr(request.app.state, "models", {}) or {}
    machines = sorted(models)
    default = "fan" if "fan" in models else (machines[0] if machines else None)
    return {
        "status": "ok",
        "project": "Stethos",
        "model_loaded": bool(models),
        "machine_type": default,
        "machines": machines,
        "models": {
            machine: {
                "model": model.model_type,
                "machine_type": model.machine_type,
                "evaluation": model.evaluation,
            }
            for machine, model in sorted(models.items())
        },
    }


@app.get("/api/ready")
def readiness(request: Request):
    """Lightweight readiness probe for local or container deployments."""
    init_db()
    models = getattr(request.app.state, "models", {}) or {}
    return {
        "ready": True,
        "database": "ok",
        "models_loaded": len(models),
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
        except Exception as error:
            logger.warning("Audio decode failed for %s: %s", filename, error)
            raise HTTPException(
                status_code=400,
                detail=(
                    "Could not decode this WAV file. "
                    "It may be damaged or not valid audio."
                ),
            ) from error

        try:
            validate_audio_duration(audio)
            features = summarize_audio(audio)
            vector = extract_feature_vector(audio)
        except ValueError as error:
            logger.info("Rejected audio %s: %s", filename, error)
            raise HTTPException(status_code=400, detail=str(error)) from error
        except Exception as error:
            logger.warning("Audio analysis failed for %s: %s", filename, error)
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
            "verdict": "Unknown",
            "status": "Unknown",
            "is_anomaly": None,
            "anomaly_score": None,
            "threshold": None,
            "note": (
                "No trained model is installed for this machine type. "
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
            status=str(analysis.get("verdict", "Unknown")),
            anomaly_score=analysis.get("anomaly_score"),
            model_name=analysis.get("model"),
            features=features,
            analysis=analysis,
        )

        if analysis.get("verdict") == "Unusual":
            create_alert(
                analysis_id=record_id,
                level="critical",
                message=(
                    f"Unusual sound detected in {filename} "
                    f"(anomaly score {analysis.get('anomaly_score')}, "
                    f"threshold {analysis.get('threshold')})."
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
async def analyze_audio(
    request: Request,
    file: UploadFile = File(...),
    machine: str | None = Form(default=None),
):
    """Extract features and run the anomaly model for a machine type."""
    if not file.filename or not file.filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a WAV audio file.",
        )

    audio_bytes = await file.read(MAX_UPLOAD_BYTES + 1)

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio file is empty.")

    if len(audio_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Audio file must be 10 MB or smaller.",
        )

    # WAV files start with a RIFF header and a WAVE identifier. Reject renamed
    # or corrupted files before spending time decoding them.
    if len(audio_bytes) < 12 or audio_bytes[:4] != b"RIFF" or audio_bytes[8:12] != b"WAVE":
        raise HTTPException(
            status_code=400,
            detail="This is not a valid WAV file. Please upload a .wav audio recording.",
        )

    models = getattr(request.app.state, "models", {}) or {}
    selected_machine = machine or ("fan" if "fan" in models else None)

    if selected_machine is not None and selected_machine not in models:
        raise HTTPException(
            status_code=400,
            detail=(
                f"No model is installed for '{selected_machine}'. "
                f"Available: {', '.join(sorted(models)) or 'none'}."
            ),
        )

    model = models.get(selected_machine) if selected_machine else None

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
