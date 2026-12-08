"""Quality control patch hasil crop (T10).

Menandai patch yang dicurigai: terlalu kecil, hampir seragam (crop kosong/latar),
gelap total, atau terlalu terang. Menulis `archive/manifests/rejected_samples.csv`
tambahan baris dengan `reasons` berawalan "QC:".
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ml.utils import get_logger, read_csv, rel_to_root, resolve_path, write_csv

logger = get_logger("ml.qc")

QC_FIELDS = ["split", "country", "filename", "path_xml", "reasons"]

# Ambang QC (dapat disesuaikan).
MIN_STD = 8.0          # standar deviasi piksel; di bawah ini = patch nyaris seragam
MIN_MEAN = 15.0        # rata-rata kecerahan; di bawah ini = terlalu gelap
MAX_MEAN = 245.0       # di atas ini = terlalu terang / overexposed
MIN_PATCH_SIZE = 32    # sisi minimum patch (piksel)


def check_patch(patch: np.ndarray) -> list[str]:
    """Kembalikan daftar alasan patch dianggap bermasalah (kosong = lolos QC)."""
    reasons: list[str] = []
    h, w = patch.shape[:2]
    if min(h, w) < MIN_PATCH_SIZE:
        reasons.append(f"QC: patch terlalu kecil ({w}x{h})")

    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    mean, std = float(gray.mean()), float(gray.std())
    if std < MIN_STD:
        reasons.append(f"QC: patch nyaris seragam (std={std:.1f})")
    if mean < MIN_MEAN:
        reasons.append(f"QC: patch terlalu gelap (mean={mean:.1f})")
    if mean > MAX_MEAN:
        reasons.append(f"QC: patch terlalu terang (mean={mean:.1f})")
    return reasons


def run_qc(patches_csv: str | Path = "archive/manifests/patches.csv") -> list[dict]:
    """Periksa semua patch di patches.csv; kembalikan baris yang gagal QC."""
    rows = read_csv(patches_csv)
    flagged: list[dict] = []
    for row in rows:
        path = resolve_path(row["patch_path"])
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            flagged.append(
                {
                    "split": row["split"],
                    "country": row["country"],
                    "filename": Path(row["patch_path"]).name,
                    "path_xml": row["patch_path"],
                    "reasons": "QC: file patch tidak dapat dibuka",
                }
            )
            continue
        reasons = check_patch(image)
        if reasons:
            flagged.append(
                {
                    "split": row["split"],
                    "country": row["country"],
                    "filename": Path(row["patch_path"]).name,
                    "path_xml": row["patch_path"],
                    "reasons": "; ".join(reasons),
                }
            )

    out = resolve_path("archive/manifests/rejected_samples_qc.csv")
    write_csv(out, flagged, QC_FIELDS)
    logger.info(
        "QC selesai: %d/%d patch ditandai -> %s",
        len(flagged),
        len(rows),
        rel_to_root(out),
    )
    return flagged


def class_distribution(patches_csv: str | Path = "archive/manifests/patches.csv") -> dict:
    """Hitung distribusi jumlah patch per split dan per kelas."""
    rows = read_csv(patches_csv)
    dist: dict[str, dict[str, int]] = {}
    for row in rows:
        dist.setdefault(row["split"], {}).setdefault(row["class_id"], 0)
        dist[row["split"]][row["class_id"]] += 1
    return dist


if __name__ == "__main__":
    run_qc()
