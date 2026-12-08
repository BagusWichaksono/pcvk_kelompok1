"""Eksperimen SVM Fase C: tuning group-aware, pemilihan model, evaluasi final.

Alur (T20-T25):
1. Muat feature matrix per split.
2. Untuk setiap skenario C1-C5 x kernel Linear/RBF:
   - tuning C (dan gamma untuk RBF) dengan StratifiedGroupKFold pada TRAIN,
   - evaluasi pada VALIDATION (test tidak disentuh).
3. Pilih kandidat terbaik berdasarkan macro F1 validation.
4. Refit pada train+validation, evaluasi TEST sekali.
5. Simpan model, metrik, dan metadata.

Jalankan dari root repo:
    python -m ml.train
    python -m ml.train --scenarios C1_color,C5_color_glcm_ltp --kernels rbf
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ml import evaluate as ev
from ml.utils import get_logger, load_config, resolve_path

logger = get_logger("ml.train")

PREFIX = {"color": "color_", "glcm": "glcm_", "ltp": "ltp_"}


def load_split(features_dir: str | Path, split: str) -> dict:
    """Muat satu feature matrix (.npz) menjadi dict biasa."""
    path = resolve_path(features_dir) / f"{split}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"feature matrix belum ada: {path}")
    data = np.load(path, allow_pickle=False)
    return {
        "X": data["X"].astype(np.float64),
        "y": data["y"].astype(str),
        "groups": data["group_id"].astype(str),
        "paths": data["patch_path"].astype(str),
        "feature_names": [str(n) for n in data["feature_names"]],
        "split": split,
    }


def select_columns(names: list[str], descriptors: list[str]) -> np.ndarray:
    """Indeks kolom untuk descriptor terpilih (berdasarkan prefix nama fitur)."""
    prefixes = tuple(PREFIX[d] for d in descriptors)
    return np.array([i for i, name in enumerate(names) if name.startswith(prefixes)])


def build_pipeline(kernel: str, config: dict, C: float, gamma=None):
    """Pipeline scaler + SVC (scaling selalu di dalam CV, tanpa leakage)."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    svc_kwargs = {
        "kernel": kernel,
        "C": C,
        "class_weight": config["svm"].get("class_weight", "balanced"),
        "cache_size": float(config["svm"].get("cache_size", 1000)),
    }
    if kernel == "rbf":
        svc_kwargs["gamma"] = gamma if gamma is not None else "scale"
    return Pipeline([("scaler", StandardScaler()), ("svc", SVC(**svc_kwargs))])


def param_grid(kernel: str, config: dict) -> dict:
    """Grid hyperparameter dari configs/experiment.yaml."""
    grid = config["svm"]["grids"][kernel]
    result: dict[str, list] = {}
    for key, values in grid.items():
        result[f"svc__{key}"] = list(values)
    return result


def run_configuration(
    scenario: str,
    descriptors: list[str],
    kernel: str,
    data: dict[str, dict],
    config: dict,
    jobs: int,
) -> dict:
    """Tuning pada train + evaluasi validation untuk satu skenario/kernel."""
    from sklearn.base import clone
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

    train = data["train"]
    val = data["validation"]
    columns = select_columns(train["feature_names"], descriptors)
    names = [train["feature_names"][i] for i in columns]
    X_train, X_val = train["X"][:, columns], val["X"][:, columns]

    seed = int(config.get("seed", 42))
    cv_cfg = config.get("cv", {})
    splitter = StratifiedGroupKFold(
        n_splits=int(cv_cfg.get("n_splits", 3)),
        shuffle=bool(cv_cfg.get("shuffle", True)),
        random_state=seed,
    )
    grid = param_grid(kernel, config)
    estimator = build_pipeline(
        kernel,
        config,
        C=grid["svc__C"][0],
        gamma=(grid.get("svc__gamma") or ["scale"])[0],
    )

    search = GridSearchCV(
        estimator,
        grid,
        scoring=config.get("selection", {}).get("metric", "f1_macro"),
        cv=splitter,
        n_jobs=jobs,
        refit=True,
        error_score="raise",
    )
    logger.info(
        "[%s/%s] tuning %d kombinasi x %d fold pada %d sampel train",
        scenario,
        kernel,
        int(np.prod([len(v) for v in grid.values()])),
        splitter.n_splits,
        len(X_train),
    )
    started = time.time()
    search.fit(X_train, train["y"], groups=train["groups"])
    fit_seconds = time.time() - started

    predict_started = time.time()
    y_pred = search.best_estimator_.predict(X_val)
    predict_seconds = time.time() - predict_started

    labels = sorted(set(train["y"]))
    metrics = ev.compute_metrics(val["y"], y_pred, labels)
    row = {
        "scenario": scenario,
        "descriptors": "+".join(descriptors),
        "n_features": len(columns),
        "kernel": kernel,
        "best_params": json.dumps({k: str(v) for k, v in search.best_params_.items()}),
        "cv_macro_f1": float(search.best_score_),
        "val_accuracy": metrics["accuracy"],
        "val_macro_f1": metrics["macro_f1"],
        "val_macro_precision": metrics["macro_precision"],
        "val_macro_recall": metrics["macro_recall"],
        "val_f1_D00": metrics["per_class"].get("D00", {}).get("f1", 0.0),
        "val_f1_D10": metrics["per_class"].get("D10", {}).get("f1", 0.0),
        "val_f1_D20": metrics["per_class"].get("D20", {}).get("f1", 0.0),
        "val_f1_D40": metrics["per_class"].get("D40", {}).get("f1", 0.0),
        "fit_seconds": round(fit_seconds, 1),
        "predict_seconds": round(predict_seconds, 3),
        "_best_params": {k: _plain(v) for k, v in search.best_params_.items()},
    }
    logger.info(
        "[%s/%s] CV F1 %.4f | val acc %.4f | val macro F1 %.4f (%s, %.0fs)",
        scenario,
        kernel,
        row["cv_macro_f1"],
        row["val_accuracy"],
        row["val_macro_f1"],
        row["best_params"],
        fit_seconds,
    )
    row["_estimator"] = search.best_estimator_
    row["_names"] = names
    row["_columns"] = columns
    return row


def _plain(value):
    """Ubah nilai numpy/str menjadi tipe Python biasa."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def write_comparison(rows: list[dict], path: str | Path) -> Path:
    """Tulis tabel perbandingan kandidat (tanpa kolom internal `_`)."""
    import csv

    fields = [
        "scenario",
        "descriptors",
        "n_features",
        "kernel",
        "best_params",
        "cv_macro_f1",
        "val_accuracy",
        "val_macro_f1",
        "val_macro_precision",
        "val_macro_recall",
        "val_f1_D00",
        "val_f1_D10",
        "val_f1_D20",
        "val_f1_D40",
        "fit_seconds",
        "predict_seconds",
    ]
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return out


def write_summary(rows: list[dict], best: dict, path: str | Path) -> Path:
    """Ringkasan markdown: tabel kandidat + alasan pemilihan."""
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Perbandingan Kandidat Model (Validation)",
        "",
        "Kandidat dipilih berdasarkan **macro F1 pada validation**, bukan test.",
        "Tie-break: CV macro F1 lalu jumlah fitur lebih sedikit.",
        "",
        "| Skenario | Fitur | Kernel | Param terbaik | CV F1 | Val acc | Val macro F1 | D00 | D10 | D20 | D40 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in sorted(rows, key=lambda r: -r["val_macro_f1"]):
        lines.append(
            f"| {row['scenario']} | {row['n_features']} | {row['kernel']} | "
            f"`{row['best_params']}` | {row['cv_macro_f1']:.4f} | {row['val_accuracy']:.4f} | "
            f"**{row['val_macro_f1']:.4f}** | {row['val_f1_D00']:.3f} | {row['val_f1_D10']:.3f} | "
            f"{row['val_f1_D20']:.3f} | {row['val_f1_D40']:.3f} |"
        )
    lines += [
        "",
        f"**Kandidat terpilih:** `{best['scenario']}` + kernel `{best['kernel']}` "
        f"(validation macro F1 **{best['val_macro_f1']:.4f}**, CV {best['cv_macro_f1']:.4f}).",
        "",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _versions() -> dict[str, str]:
    import cv2
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "opencv": cv2.__version__,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Eksperimen SVM Fase C (T20-T25)")
    parser.add_argument("--scenarios", default="", help="subset skenario, mis. C1_color,C5_color_glcm_ltp")
    parser.add_argument("--kernels", default="", help="subset kernel: linear,rbf")
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--skip-final", action="store_true", help="hanya tahap perbandingan")
    args = parser.parse_args(argv)

    config = load_config("configs/experiment.yaml")
    features_dir = config["data"]["features_dir"]
    data = {split: load_split(features_dir, split) for split in ("train", "validation", "test")}
    names = data["train"]["feature_names"]
    labels = sorted(set(data["train"]["y"]))
    logger.info(
        "data: train %d | validation %d | test %d | fitur %d",
        len(data["train"]["X"]),
        len(data["validation"]["X"]),
        len(data["test"]["X"]),
        len(names),
    )

    scenarios = config["scenarios"]
    chosen_scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()] or list(scenarios)
    chosen_kernels = [k.strip() for k in args.kernels.split(",") if k.strip()] or list(
        config.get("kernels", ["linear", "rbf"])
    )

    rows: list[dict] = []
    for scenario in chosen_scenarios:
        descriptors = list(scenarios[scenario]["descriptors"])
        for kernel in chosen_kernels:
            row = run_configuration(scenario, descriptors, kernel, data, config, args.jobs)
            rows.append(row)
            write_comparison(rows, f"{config['paths']['results_dir']}/comparison.csv")

    # Pemilihan kandidat: macro F1 validation, tie-break CV lalu fitur lebih sedikit.
    best = sorted(
        rows,
        key=lambda r: (-r["val_macro_f1"], -r["cv_macro_f1"], r["n_features"]),
    )[0]
    write_comparison(rows, f"{config['paths']['results_dir']}/comparison.csv")
    write_summary(rows, best, f"{config['paths']['results_dir']}/summary.md")
    logger.info(
        "kandidat terpilih: %s / %s (val macro F1 %.4f)",
        best["scenario"],
        best["kernel"],
        best["val_macro_f1"],
    )

    if args.skip_final:
        logger.info("--skip-final: evaluasi test tidak dijalankan")
        return 0

    # T24: refit pada train+validation, evaluasi test SEKALI.
    from sklearn.base import clone

    train, val, test = data["train"], data["validation"], data["test"]
    columns = best["_columns"]
    X_final = np.vstack([train["X"][:, columns], val["X"][:, columns]])
    y_final = np.concatenate([train["y"], val["y"]])
    final_model = clone(best["_estimator"])
    logger.info("refit model final pada train+validation (%d sampel)", len(X_final))
    final_model.fit(X_final, y_final)

    y_pred = final_model.predict(test["X"][:, columns])
    test_metrics = ev.compute_metrics(test["y"], y_pred, labels)
    logger.info(
        "TEST: acc %.4f | macro F1 %.4f | per kelas %s",
        test_metrics["accuracy"],
        test_metrics["macro_f1"],
        {k: round(v["f1"], 3) for k, v in test_metrics["per_class"].items()},
    )

    metrics_dir = config["paths"]["metrics_dir"]
    results_dir = config["paths"]["results_dir"]
    ev.save_json(test_metrics, f"{metrics_dir}/metrics.json")
    ev.save_classification_report(test_metrics, f"{metrics_dir}/classification_report.csv")
    ev.save_confusion_matrix(
        test_metrics,
        f"{config['paths']['figures_dir']}/confusion_matrix.png",
        title=f"Test — {best['scenario']} / {best['kernel']}",
    )

    by_country = ev.per_country_metrics(
        test["groups"], test["y"], y_pred, labels
    )
    ev.save_json(by_country, f"{metrics_dir}/metrics_per_country.json")

    # T25: simpan model + metadata.
    import joblib

    model_path = resolve_path(f"{config['paths']['models_dir']}/road_damage_svm.joblib")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)

    scenario_cfg = config["scenarios"][best["scenario"]]
    used_features = best["_names"]
    feature_config = {
        "descriptors": scenario_cfg["descriptors"],
        "color": config["features"]["color"],
        "glcm": config["features"]["glcm"],
        "ltp": config["features"]["ltp"],
    }
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": int(config.get("seed", 42)),
        "model_type": "sklearn Pipeline(StandardScaler, SVC)",
        "kernel": best["kernel"],
        "best_params": best["_best_params"],
        "scenario": best["scenario"],
        "descriptors": scenario_cfg["descriptors"],
        "feature_config": feature_config,
        "feature_names": used_features,
        "n_features": len(used_features),
        "patch_size": int(config.get("preprocess", {}).get("patch_size", 128)),
        "classes": labels,
        "input": "citra patch BGR uint8 (OpenCV), satu kerusakan per patch",
        "training": {
            "train_samples": int(len(train["X"])),
            "validation_samples": int(len(val["X"])),
            "test_samples": int(len(test["X"])),
            "class_distribution_train": {
                label: int((train["y"] == label).sum()) for label in labels
            },
            "class_distribution_test": {
                label: int((test["y"] == label).sum()) for label in labels
            },
            "split": "group-aware 70/15/15 by image (lihat archive/manifests/splits.csv)",
        },
        "validation_result": {
            "macro_f1": best["val_macro_f1"],
            "accuracy": best["val_accuracy"],
            "cv_macro_f1": best["cv_macro_f1"],
        },
        "test_result": {
            "macro_f1": test_metrics["macro_f1"],
            "accuracy": test_metrics["accuracy"],
            "per_class_f1": {k: v["f1"] for k, v in test_metrics["per_class"].items()},
        },
        "candidate_selection": {
            "metric": "macro F1 validation",
            "n_candidates": len(rows),
        },
        "dataset": {
            "name": "RDD2020 (Road Damage Dataset 2020)",
            "source": "Mendeley Data / sekilab",
            "license": "lihat Mendeley Data versi dataset (CC BY-NC 3.0)",
            "countries": ["Czech", "India", "Japan"],
            "raw_root": "archive/raw/rdd2020",
            "manifest": "archive/manifests/patches.csv",
        },
        "versions": _versions(),
    }
    ev.save_json(metadata, f"{config['paths']['metadata_dir']}/model_metadata.json")
    ev.save_json(metadata, f"{results_dir}/final_model_metadata.json")

    # Uji load ulang + prediksi konsisten.
    reloaded = joblib.load(model_path)
    sample = test["X"][:1, columns]
    predicted = reloaded.predict(sample)[0]
    assert predicted == y_pred[0], "prediksi model hasil load ulang tidak konsisten"
    logger.info(
        "model tersimpan: %s (contoh prediksi ulang: %s, asli: %s)",
        model_path,
        predicted,
        y_pred[0],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
