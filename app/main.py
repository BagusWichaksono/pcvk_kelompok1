"""Backend FastAPI: klasifikasi satu patch kerusakan jalan (T27/T28).

Endpoint:
    GET  /               -> halaman upload (static/index.html)
    GET  /api/health     -> status server + model
    GET  /api/metrics    -> metrik test model final
    POST /api/predict    -> klasifikasi satu file gambar patch
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ml.predict import (
    InvalidPatchError,
    ModelContractError,
    ModelNotAvailableError,
    PatchPredictor,
)
from ml.utils import REPO_ROOT, get_logger

logger = get_logger("app.main")

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "application/octet-stream"}

DEFAULT_MODEL = REPO_ROOT / "artifacts/models/road_damage_svm.joblib"
DEFAULT_METADATA = REPO_ROOT / "artifacts/metadata/model_metadata.json"
DEFAULT_METRICS = REPO_ROOT / "artifacts/metrics/metrics.json"
DEFAULT_STATIC = REPO_ROOT / "app/static"


def create_app(
    model_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
    metrics_path: str | Path | None = None,
    static_dir: str | Path | None = None,
) -> FastAPI:
    """Buat aplikasi FastAPI; path dapat di-override untuk test."""
    model_file = Path(model_path) if model_path else DEFAULT_MODEL
    metadata_file = Path(metadata_path) if metadata_path else DEFAULT_METADATA
    metrics_file = Path(metrics_path) if metrics_path else DEFAULT_METRICS
    static_root = Path(static_dir) if static_dir else DEFAULT_STATIC

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = None
        app.state.load_error = None
        try:
            app.state.predictor = PatchPredictor(model_file, metadata_file)
        except ModelNotAvailableError as exc:
            app.state.load_error = str(exc)
            logger.warning("model belum tersedia: %s", exc)
        yield

    app = FastAPI(
        title="Road Damage Patch Classifier",
        description=(
            "Klasifikasi SATU patch/crop kerusakan jalan (D00/D10/D20/D40). "
            "Bukan pendeteksi lokasi otomatis pada foto jalan penuh."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    if static_root.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_root)), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        index_file = static_root / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=404, detail="halaman frontend tidak ditemukan")
        return FileResponse(index_file)

    @app.get("/api/health")
    def health() -> dict:
        predictor: PatchPredictor | None = app.state.predictor
        return {
            "status": "ok" if predictor else "degraded",
            "model_loaded": predictor is not None,
            "model_name": predictor.model_name if predictor else None,
            "classes": predictor.classes if predictor else [],
            "error": app.state.load_error,
        }

    @app.get("/api/metrics")
    def metrics() -> dict:
        if not metrics_file.is_file():
            raise HTTPException(
                status_code=503, detail="metrik model belum tersedia (jalankan training)"
            )
        test_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        predictor: PatchPredictor | None = app.state.predictor
        metadata = predictor.metadata if predictor else {}
        return {
            "model": {
                "name": predictor.model_name if predictor else None,
                "scenario": metadata.get("scenario"),
                "kernel": metadata.get("kernel"),
                "n_features": metadata.get("n_features"),
                "classes": metadata.get("classes", []),
                "created_at": metadata.get("created_at"),
            },
            "test": test_metrics,
        }

    @app.post("/api/predict")
    async def predict(file: UploadFile = File(...)) -> dict:
        predictor: PatchPredictor | None = app.state.predictor
        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail="model belum tersedia; jalankan training lalu mulai ulang server",
            )

        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=415, detail="tipe file tidak didukung; gunakan JPG, JPEG, atau PNG"
            )
        if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(status_code=415, detail="content-type harus berupa gambar")

        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if not content:
            raise HTTPException(status_code=400, detail="file kosong")
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"ukuran file melebihi batas {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
            )

        image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(
                status_code=400, detail="file gambar rusak atau bukan gambar yang valid"
            )
        try:
            return predictor.predict(image)
        except InvalidPatchError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ModelContractError as exc:
            logger.error("kontrak model bermasalah: %s", exc)
            raise HTTPException(
                status_code=500, detail="model dan fitur tidak kompatibel; latih ulang model"
            ) from exc

    return app


app = create_app()
