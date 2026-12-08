"""Smoke test frontend & integrasi browser-level (T33).

Tidak memakai Selenium: memastikan HTML/CSS/JS yang disajikan backend memuat
elemen, endpoint, dan pesan yang benar. Uji unggah-hasil end-to-end ada di
`tests/test_api.py`.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app

REQUIRED_IDS = [
    "file-input",
    "drop-zone",
    "preview",
    "predict-btn",
    "status",
    "error-box",
    "result-section",
    "result-class",
    "result-name",
    "result-desc",
    "result-model",
    "scores-section",
    "metrics-body",
    "metrics-accuracy",
    "metrics-f1",
    "health-badge",
]


def _client(dummy_artifacts):
    app = create_app(
        model_path=dummy_artifacts["model"],
        metadata_path=dummy_artifacts["metadata"],
        metrics_path=dummy_artifacts["metrics"],
    )
    return TestClient(app)


def test_halaman_memuat_elemen_ui(dummy_artifacts):
    with _client(dummy_artifacts) as client:
        html = client.get("/").text

    for element_id in REQUIRED_IDS:
        assert f'id="{element_id}"' in html, f"id hilang: {element_id}"


def test_halaman_menjelaskan_bahwa_input_adalah_patch(dummy_artifacts):
    with _client(dummy_artifacts) as client:
        html = " ".join(client.get("/").text.lower().split())

    assert "patch" in html
    assert "bukan" in html and "foto jalan penuh" in html


def test_halaman_tidak_menyebut_confidence(dummy_artifacts):
    with _client(dummy_artifacts) as client:
        html = client.get("/").text.lower()
        script = client.get("/static/app.js").text.lower()

    assert "bukan probabilitas" in html
    assert "confidence" not in html
    assert "confidence" not in script


def test_javascript_menghubungi_endpoint_yang_benar(dummy_artifacts):
    with _client(dummy_artifacts) as client:
        script = client.get("/static/app.js").text

    assert "/api/predict" in script
    assert "/api/metrics" in script
    assert "/api/health" in script
    assert "FormData" in script
    assert "5 * 1024 * 1024" in script


def test_css_memiliki_layout_responsif(dummy_artifacts):
    with _client(dummy_artifacts) as client:
        css = client.get("/static/styles.css").text

    assert "@media" in css
    assert "grid-template-columns" in css
