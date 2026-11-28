import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.audio_features import extract_audio_features

app = FastAPI(title="Stethos API")

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "project": "Stethos"}


@app.post("/api/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    """Extract acoustic features from an uploaded WAV recording."""
    if not file.filename or not file.filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a WAV audio file."
        )

    audio_bytes = await file.read()

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio file is empty.")

    if len(audio_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Audio file must be 10 MB or smaller."
        )

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = Path(temp_file.name)

        features = extract_audio_features(str(temp_path))
    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=(
                "Could not analyze this audio file. "
                "Please upload a valid WAV recording."
            )
        ) from error
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    return {
        "filename": file.filename,
        "size_bytes": len(audio_bytes),
        "features": features,
    }
