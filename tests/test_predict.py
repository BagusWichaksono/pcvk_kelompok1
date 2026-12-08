"""Test inferensi patch (T28/T32): kontrak fitur, error input, konsistensi label."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml.features import extract_features
from ml.predict import (
    InvalidPatchError,
    ModelContractError,
    ModelNotAvailableError,
    PatchPredictor,
    load_predictor,
)


def test_fitur_prediksi_sama_dengan_training(dummy_artifacts, sample_patch, experiment_config):
    """Jumlah/urutan kolom fitur prediksi harus sama dengan metadata model."""
    vector, names = extract_features(sample_patch, experiment_config)

    assert len(names) == len(dummy_artifacts["feature_names"]) == 152
    assert names == dummy_artifacts["feature_names"]
    assert vector.shape == (152,)
    assert np.isfinite(vector).all()


def test_predictor_mengembalikan_kelas_dan_skor(dummy_artifacts, sample_patch):
    """Prediksi valid: kelas termasuk label, ada nama kelas dan skor keputusan."""
    predictor = PatchPredictor(dummy_artifacts["model"], dummy_artifacts["metadata"])
    result = predictor.predict(sample_patch)

    assert result["predicted_class"] in dummy_artifacts["classes"]
    assert "Pothole" in result["class_name"] or "crack" in result["class_name"].lower()
    assert result["model_name"].startswith("SVM")
    assert len(result["decision_scores"]) == 4
    assert {row["class_id"] for row in result["decision_scores"]} == set(
        dummy_artifacts["classes"]
    )
    assert all(isinstance(row["score"], float) for row in result["decision_scores"])


def test_predictor_menolak_patch_terlalu_kecil(dummy_artifacts):
    """Patch < 16 px harus error terkontrol, bukan crash."""
    predictor = PatchPredictor(dummy_artifacts["model"], dummy_artifacts["metadata"])
    tiny = np.zeros((8, 8, 3), dtype=np.uint8)

    with pytest.raises(InvalidPatchError):
        predictor.predict(tiny)


def test_predictor_menolak_urutan_fitur_berbeda(dummy_artifacts, sample_patch, tmp_path: Path):
    """Metadata dengan urutan fitur berbeda harus dideteksi (kontrak model)."""
    metadata = json.loads(Path(dummy_artifacts["metadata"]).read_text())
    metadata["feature_names"] = list(reversed(metadata["feature_names"]))
    broken = tmp_path / "broken_metadata.json"
    broken.write_text(json.dumps(metadata), encoding="utf-8")

    predictor = PatchPredictor(dummy_artifacts["model"], broken)
    with pytest.raises(ModelContractError):
        predictor.predict(sample_patch)


def test_model_tidak_ada(tmp_path: Path):
    """Artefak hilang harus memunculkan ModelNotAvailableError yang jelas."""
    with pytest.raises(ModelNotAvailableError):
        load_predictor(tmp_path / "tidak_ada.joblib", tmp_path / "tidak_ada.json")


def test_input_grayscale_diterima(dummy_artifacts):
    """Patch grayscale diterima dan diproses seperti 3 kanal."""
    predictor = PatchPredictor(dummy_artifacts["model"], dummy_artifacts["metadata"])
    gray = np.full((64, 64), 120, dtype=np.uint8)
    assert predictor.predict(gray)["predicted_class"] in dummy_artifacts["classes"]
