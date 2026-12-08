"""Test API FastAPI (T27/T28/T32)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import MAX_UPLOAD_BYTES, create_app


def _encoded(image: np.ndarray, ext: str = ".jpg") -> bytes:
    ok, buffer = cv2.imencode(ext, image)
    assert ok
    return buffer.tobytes()


@pytest.fixture()
def client(dummy_artifacts):
    app = create_app(
        model_path=dummy_artifacts["model"],
        metadata_path=dummy_artifacts["metadata"],
        metrics_path=dummy_artifacts["metrics"],
    )
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def patch_image() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)


def test_health_dengan_model(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["classes"] == ["D00", "D10", "D20", "D40"]
    assert body["model_name"]


def test_health_tanpa_model(tmp_path: Path):
    """Tanpa artefak: server hidup, health melaporkan model belum siap."""
    app = create_app(
        model_path=tmp_path / "tidak_ada.joblib",
        metadata_path=tmp_path / "tidak_ada.json",
    )
    with TestClient(app) as client:
        body = client.get("/api/health").json()
        assert body["status"] == "degraded"
        assert body["model_loaded"] is False
        assert body["error"]


def test_metrics(client):
    body = client.get("/api/metrics").json()
    assert 0.0 <= body["test"]["accuracy"] <= 1.0
    assert body["test"]["n_samples"] == 48
    assert set(body["test"]["per_class"]) == {"D00", "D10", "D20", "D40"}
    assert body["model"]["n_features"] == 152


def test_metrics_belum_ada(tmp_path: Path):
    app = create_app(
        model_path=tmp_path / "m.joblib",
        metadata_path=tmp_path / "m.json",
        metrics_path=tmp_path / "tidak_ada.json",
    )
    with TestClient(app) as client:
        assert client.get("/api/metrics").status_code == 503


@pytest.mark.parametrize("ext", [".jpg", ".png"])
def test_predict_gambar_valid(client, patch_image, ext):
    response = client.post(
        "/api/predict",
        files={"file": (f"patch{ext}", _encoded(patch_image, ext), f"image/{ext[1:]}")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_class"] in {"D00", "D10", "D20", "D40"}
    assert body["class_name"]
    assert body["model_name"].startswith("SVM")
    assert len(body["decision_scores"]) == 4
    assert "confidence" not in body
    assert "probability" not in body


def test_predict_file_kosong(client):
    response = client.post(
        "/api/predict", files={"file": ("kosong.jpg", b"", "image/jpeg")}
    )
    assert response.status_code == 400


def test_predict_file_rusak(client):
    response = client.post(
        "/api/predict", files={"file": ("rusak.jpg", b"bukan gambar", "image/jpeg")}
    )
    assert response.status_code == 400


def test_predict_tipe_tidak_didukung(client):
    response = client.post(
        "/api/predict", files={"file": ("catatan.txt", b"halo", "text/plain")}
    )
    assert response.status_code == 415


def test_predict_ukuran_berlebih(client):
    payload = b"x" * (MAX_UPLOAD_BYTES + 10)
    response = client.post(
        "/api/predict", files={"file": ("besar.jpg", payload, "image/jpeg")}
    )
    assert response.status_code == 413


def test_predict_patch_terlalu_kecil(client):
    tiny = np.zeros((8, 8, 3), dtype=np.uint8)
    response = client.post(
        "/api/predict", files={"file": ("kecil.jpg", _encoded(tiny), "image/jpeg")}
    )
    assert response.status_code == 422


def test_predict_tanpa_model(tmp_path: Path, patch_image):
    app = create_app(
        model_path=tmp_path / "tidak_ada.joblib",
        metadata_path=tmp_path / "tidak_ada.json",
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/predict",
            files={"file": ("patch.jpg", _encoded(patch_image), "image/jpeg")},
        )
        assert response.status_code == 503


def test_index_dan_static(client):
    index = client.get("/")
    assert index.status_code == 200
    assert "text/html" in index.headers["content-type"]
    assert 'id="file-input"' in index.text

    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
