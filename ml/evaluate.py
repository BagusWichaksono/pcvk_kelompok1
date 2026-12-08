"""Metrik evaluasi model (T23/T24): per kelas, confusion matrix, per negara."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ml.utils import resolve_path


def compute_metrics(y_true, y_pred, labels: list[str]) -> dict:
    """Hitung accuracy, macro/weighted P-R-F1, dan metrik per kelas."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_f1 = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )[2]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(labels)
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "labels": labels,
        "n_samples": int(len(y_true)),
    }


def save_confusion_matrix(metrics: dict, path: str | Path, title: str | None = None) -> Path:
    """Simpan confusion matrix sebagai PNG (matplotlib Agg, tanpa display)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = metrics["labels"]
    matrix = np.asarray(metrics["confusion_matrix"])
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(labels)), labels=labels)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label asli")
    if title:
        ax.set_title(title)

    threshold = matrix.max() / 2 if matrix.size and matrix.max() > 0 else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > threshold else "black",
                fontsize=9,
            )
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def save_classification_report(metrics: dict, path: str | Path) -> Path:
    """Simpan precision/recall/F1 per kelas sebagai CSV."""
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "precision", "recall", "f1", "support"])
        for label, values in metrics["per_class"].items():
            writer.writerow(
                [label, values["precision"], values["recall"], values["f1"], values["support"]]
            )
        writer.writerow(
            [
                "macro_avg",
                metrics["macro_precision"],
                metrics["macro_recall"],
                metrics["macro_f1"],
                metrics["n_samples"],
            ]
        )
        writer.writerow(["accuracy", metrics["accuracy"], "", "", metrics["n_samples"]])
    return out


def per_country_metrics(groups, y_true, y_pred, labels: list[str]) -> dict:
    """Metrik per negara; `groups` berbentuk `<country>/<stem>`."""
    countries = np.array([str(g).split("/")[0] for g in groups])
    result: dict[str, dict] = {}
    for country in sorted(set(countries)):
        mask = countries == country
        if mask.sum() == 0:
            continue
        metrics = compute_metrics(np.asarray(y_true)[mask], np.asarray(y_pred)[mask], labels)
        result[country] = {
            "n_samples": metrics["n_samples"],
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "per_class_f1": {k: v["f1"] for k, v in metrics["per_class"].items()},
        }
    return result


def save_json(data: dict, path: str | Path) -> Path:
    """Tulis dict ke JSON (indent 2, aman untuk nilai numpy)."""
    out = resolve_path(path)

    def _default(value):  # noqa: ANN001
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"tidak bisa serialisasi: {type(value)}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, default=_default), encoding="utf-8")
    return out
