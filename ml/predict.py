"""Inferensi patch kerusakan jalan (T28).

Modul ini adalah satu-satunya jalur prediksi: preprocessing citra, ekstraksi
fitur (fungsi yang sama dengan training), lalu pipeline SVM. `app/main.py`
tidak boleh mengimplementasikan ulang fitur.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ml.features import extract_features
from ml.preprocessing import ensure_bgr_uint8
from ml.utils import get_logger, resolve_path

logger = get_logger("ml.predict")

CLASS_NAMES = {
    "D00": "Longitudinal crack (retak memanjang)",
    "D10": "Transverse crack (retak melintang)",
    "D20": "Alligator crack (retak buaya)",
    "D40": "Pothole (lubang)",
}

CLASS_DESCRIPTIONS = {
    "D00": "Retak menerus memanjang searah perjalanan jalan.",
    "D10": "Retak melintang tegak lurus arah jalan.",
    "D20": "Retak saling terhubung membentuk jaring seperti kulit buaya.",
    "D40": "Lubang pada permukaan perkerasan jalan.",
}

MIN_PATCH_SIDE = 16


class ModelNotAvailableError(RuntimeError):
    """Artefak model/metadata belum tersedia di disk."""


class ModelContractError(RuntimeError):
    """Fitur hasil ekstraksi tidak cocok dengan fitur saat training."""


class InvalidPatchError(ValueError):
    """Citra input tidak memenuhi syarat sebagai patch."""


class PatchPredictor:
    """Pembungkus model final: load sekali, prediksi berulang."""

    def __init__(self, model_path: str | Path, metadata_path: str | Path) -> None:
        self.model_path = resolve_path(model_path)
        self.metadata_path = resolve_path(metadata_path)
        if not self.model_path.is_file():
            raise ModelNotAvailableError(f"model tidak ditemukan: {self.model_path}")
        if not self.metadata_path.is_file():
            raise ModelNotAvailableError(f"metadata model tidak ditemukan: {self.metadata_path}")

        import joblib

        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.model = joblib.load(self.model_path)
        self.classes: list[str] = list(self.metadata["classes"])
        self.feature_names: list[str] = list(self.metadata["feature_names"])
        self.feature_config = {
            "features": self.metadata["feature_config"],
            "preprocess": {"patch_size": int(self.metadata.get("patch_size", 128))},
        }
        self.kernel = self.metadata.get("kernel", "?")
        self.scenario = self.metadata.get("scenario", "?")
        self.model_name = f"SVM {str(self.kernel).upper()} ({self.scenario})"
        logger.info(
            "model dimuat: %s (%d fitur, kelas %s)",
            self.model_name,
            len(self.feature_names),
            ", ".join(self.classes),
        )

    def predict(self, image: np.ndarray) -> dict:
        """Klasifikasi satu patch BGR uint8; kembalikan dict sesuai kontrak API."""
        image = ensure_bgr_uint8(image)
        h, w = image.shape[:2]
        if min(h, w) < MIN_PATCH_SIDE:
            raise InvalidPatchError(
                f"patch terlalu kecil ({w}x{h}); minimal {MIN_PATCH_SIDE}x{MIN_PATCH_SIDE} piksel"
            )

        vector, names = extract_features(image, self.feature_config)
        if names != self.feature_names:
            raise ModelContractError(
                "urutan/daftar fitur berbeda dari saat training; model dan kode tidak kompatibel"
            )

        predicted = str(self.model.predict(vector.reshape(1, -1))[0])
        if predicted not in self.classes:
            raise ModelContractError(f"model memprediksi kelas di luar metadata: {predicted}")

        result = {
            "predicted_class": predicted,
            "class_name": CLASS_NAMES.get(predicted, predicted),
            "class_description": CLASS_DESCRIPTIONS.get(predicted, ""),
            "model_name": self.model_name,
        }

        # Skor keputusan SVM. BUKAN probabilitas/confidence; hanya urutan jarak
        # terhadap hyperplane. Tidak ditampilkan sebagai persentase.
        if hasattr(self.model, "decision_function"):
            scores = np.asarray(self.model.decision_function(vector.reshape(1, -1)))[0]
            score_classes = self.classes
            model_classes = getattr(self.model, "classes_", None)
            if model_classes is not None:
                score_classes = [str(c) for c in model_classes]
            result["decision_scores"] = [
                {"class_id": str(cls), "score": round(float(score), 4)}
                for cls, score in zip(score_classes, scores)
            ]
        return result


def load_predictor(
    model_path: str | Path = "artifacts/models/road_damage_svm.joblib",
    metadata_path: str | Path = "artifacts/metadata/model_metadata.json",
) -> PatchPredictor:
    """Muat predictor dari artefak default proyek."""
    return PatchPredictor(model_path, metadata_path)


def predict_patch(
    image: np.ndarray,
    model_path: str | Path = "artifacts/models/road_damage_svm.joblib",
    metadata_path: str | Path = "artifacts/metadata/model_metadata.json",
) -> dict:
    """Shortcut satu kali pakai (memuat model setiap panggilan)."""
    return load_predictor(model_path, metadata_path).predict(image)
