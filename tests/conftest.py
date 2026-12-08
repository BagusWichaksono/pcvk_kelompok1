"""Fixture bersama: artefak model dummy untuk test API/prediksi (T32)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml.features import feature_names
from ml.utils import load_config


@pytest.fixture()
def experiment_config() -> dict:
    """Config eksperimen asli (dipakai untuk nama & parameter fitur)."""
    return load_config("configs/experiment.yaml")


@pytest.fixture()
def dummy_artifacts(tmp_path: Path, experiment_config: dict) -> dict:
    """Model SVC kecil + metadata + metrics palsu, bukan model penelitian."""
    names = feature_names(experiment_config)
    rng = np.random.default_rng(0)
    classes = ["D00", "D10", "D20", "D40"]
    X, y = [], []
    for index, cls in enumerate(classes):
        X.append(rng.normal(loc=index * 0.5, scale=1.0, size=(12, len(names))))
        y.extend([cls] * 12)
    X = np.vstack(X)
    y = np.array(y)

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="linear", C=1.0, class_weight="balanced", decision_function_shape="ovr")),
        ]
    )
    model.fit(X, y)

    model_path = tmp_path / "dummy_model.joblib"
    joblib.dump(model, model_path)

    metadata = {
        "classes": classes,
        "feature_names": names,
        "feature_config": experiment_config["features"],
        "patch_size": 128,
        "kernel": "linear",
        "scenario": "dummy_test",
        "n_features": len(names),
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    metadata_path = tmp_path / "dummy_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metrics = {
        "accuracy": 0.5,
        "macro_f1": 0.5,
        "macro_precision": 0.5,
        "macro_recall": 0.5,
        "n_samples": 48,
        "per_class": {
            cls: {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 12} for cls in classes
        },
        "labels": classes,
        "confusion_matrix": [[12, 0, 0, 0], [0, 12, 0, 0], [0, 0, 12, 0], [0, 0, 0, 12]],
    }
    metrics_path = tmp_path / "dummy_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return {
        "model": model_path,
        "metadata": metadata_path,
        "metrics": metrics_path,
        "feature_names": names,
        "classes": classes,
    }


@pytest.fixture()
def sample_patch() -> np.ndarray:
    """Patch BGR bertekstur 128x128 (bukan gambar asli dataset)."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
