"""Test pipeline SVM Fase C: pipeline scaler+SVC, grid, dan CV group-aware."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from ml.train import build_pipeline, param_grid, run_configuration, select_columns

CONFIG = {
    "seed": 42,
    "selection": {"metric": "f1_macro"},
    "svm": {
        "class_weight": "balanced",
        "cache_size": 200,
        "grids": {"linear": {"C": [0.1, 1]}, "rbf": {"C": [1], "gamma": ["scale"]}},
    },
    "cv": {"n_splits": 3, "shuffle": True},
}


def _synthetic(n_per_class: int = 30, n_features: int = 6):
    """Data sintetis 4 kelas dengan 1 kelompok per gambar (3 gambar/kelas)."""
    rng = np.random.default_rng(0)
    labels = ["D00", "D10", "D20", "D40"]
    X, y, groups = [], [], []
    for ci, label in enumerate(labels):
        for image in range(10):
            for _ in range(n_per_class // 10):
                X.append(rng.normal(loc=ci, scale=1.0, size=n_features))
                y.append(label)
                groups.append(f"Czech/{label}_{image:03d}")
    names = [f"color_{i}" for i in range(n_features)]
    return {
        "X": np.array(X),
        "y": np.array(y),
        "groups": np.array(groups),
        "paths": np.array([f"p{i}.jpg" for i in range(len(y))]),
        "feature_names": names,
        "split": "train",
    }


def test_build_pipeline_has_scaler_inside_pipeline() -> None:
    """T21: StandardScaler harus berada di dalam Pipeline sebelum SVC."""
    pipeline = build_pipeline("linear", CONFIG, C=1.0)
    assert [name for name, _ in pipeline.steps] == ["scaler", "svc"]
    assert pipeline.named_steps["svc"].kernel == "linear"
    assert pipeline.named_steps["svc"].class_weight == "balanced"


def test_param_grid_uses_pipeline_prefix() -> None:
    """Nama parameter grid harus menyasar langkah `svc` di pipeline."""
    assert param_grid("linear", CONFIG) == {"svc__C": [0.1, 1]}
    assert param_grid("rbf", CONFIG) == {"svc__C": [1], "svc__gamma": ["scale"]}


def test_select_columns_by_descriptor_prefix() -> None:
    """Subset descriptor memilih kolom sesuai prefix nama fitur."""
    names = ["color_a", "color_b", "glcm_x", "ltp_y"]
    assert select_columns(names, ["color"]).tolist() == [0, 1]
    assert select_columns(names, ["glcm", "ltp"]).tolist() == [2, 3]


def test_stratified_group_kfold_keeps_groups_whole() -> None:
    """T22: satu kelompok gambar tidak boleh terpecah ke dua fold."""
    data = _synthetic()
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    seen = []
    for train_idx, test_idx in splitter.split(data["X"], data["y"], groups=data["groups"]):
        train_groups = set(data["groups"][train_idx])
        test_groups = set(data["groups"][test_idx])
        assert train_groups.isdisjoint(test_groups)
        seen.append(test_idx)
    assert sorted(np.concatenate(seen).tolist()) == list(range(len(data["y"])))


def test_run_configuration_trains_and_scores_validation() -> None:
    """Satu konfigurasi menghasilkan skor CV dan metrik validation yang valid."""
    train = _synthetic()
    validation = _synthetic()
    row = run_configuration(
        "C1_color",
        ["color"],
        "linear",
        {"train": train, "validation": validation},
        CONFIG,
        jobs=1,
    )

    assert row["n_features"] == 6
    assert 0.0 <= row["cv_macro_f1"] <= 1.0
    assert 0.0 <= row["val_macro_f1"] <= 1.0
    assert set(row["_best_params"]) == {"svc__C"}
    assert hasattr(row["_estimator"], "predict")
