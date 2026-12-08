"""Ekstraksi feature matrix per split (T19).

Membaca `archive/manifests/patches.csv`, menghitung fitur untuk setiap patch
memakai `ml.features.extract_features`, lalu menyimpan:

    archive/features/<split>.npz   X, y, group_id, patch_path, feature_names
    archive/features/feature_schema.json

Jalankan dari root repo:
    python -m ml.build_features
    python -m ml.build_features --workers 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ml.features import extract_features, feature_names
from ml.preprocessing import load_image
from ml.utils import REPO_ROOT, get_logger, load_config, read_csv, resolve_path

logger = get_logger("ml.build_features")

_CONFIG: dict | None = None


def _worker_init(config: dict) -> None:
    """Simpan config di proses worker (sekali per proses)."""
    global _CONFIG
    _CONFIG = config


def _extract_one(path: str) -> np.ndarray:
    """Hitung vektor fitur satu patch (dipanggil di worker)."""
    assert _CONFIG is not None
    image = load_image(path)
    vector, _ = extract_features(image, _CONFIG)
    return vector.astype(np.float32)


def _package_versions() -> dict[str, str]:
    """Versi library penting untuk reproduksibilitas (T25)."""
    import cv2
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "scikit-learn": sklearn.__version__,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ekstraksi fitur Fase C (T19)")
    parser.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, default=0, help="batasi jumlah baris (debug)")
    args = parser.parse_args(argv)

    cfg = load_config("configs/experiment.yaml")
    rows = read_csv(cfg["data"]["patches_csv"])

    include_augmented = bool(cfg["data"].get("include_augmented", False))
    if not include_augmented:
        rows = [r for r in rows if r["is_augmented"] == "0"]

    if cfg["data"].get("exclude_qc_flagged", False):
        flagged = {r["path_xml"] for r in read_csv(cfg["data"]["qc_csv"])}
        before = len(rows)
        rows = [r for r in rows if r["patch_path"] not in flagged]
        logger.info("QC: %d patch dibuang karena ditandai", before - len(rows))

    if args.limit:
        rows = rows[: args.limit]

    if not rows:
        logger.error("tidak ada patch untuk diproses")
        return 1

    logger.info(
        "mengekstrak fitur %d patch (workers=%d, augmented=%s)",
        len(rows),
        args.workers,
        include_augmented,
    )

    paths = [str(resolve_path(r["patch_path"])) for r in rows]
    started = time.time()
    vectors: list[np.ndarray] = []
    step = 5000 if len(paths) >= 5000 else max(1, len(paths) // 5)
    with mp.Pool(processes=args.workers, initializer=_worker_init, initargs=(cfg,)) as pool:
        for index, vector in enumerate(
            pool.imap(_extract_one, paths, chunksize=64), start=1
        ):
            vectors.append(vector)
            if index % step == 0:
                logger.info("progres: %d/%d (%.0fs)", index, len(paths), time.time() - started)

    X = np.vstack(vectors)
    names = feature_names(cfg)
    if X.shape[1] != len(names):
        raise AssertionError(f"kolom X ({X.shape[1]}) != nama fitur ({len(names)})")

    elapsed = time.time() - started
    features_dir = resolve_path(cfg["data"]["features_dir"])
    features_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, dict[str, int]] = {}
    for split in ("train", "validation", "test"):
        mask = np.array([r["split"] == split for r in rows])
        if not mask.any():
            logger.warning("split %s kosong, dilewati", split)
            continue
        X_split = X[mask]
        y_split = np.array([r["class_id"] for r, keep in zip(rows, mask) if keep])
        groups_split = np.array(
            [r["source_image_id"] for r, keep in zip(rows, mask) if keep]
        )
        patch_paths = np.array(
            [r["patch_path"] for r, keep in zip(rows, mask) if keep]
        )
        out = features_dir / f"{split}.npz"
        np.savez(
            out,
            X=X_split,
            y=y_split,
            group_id=groups_split,
            patch_path=patch_paths,
            feature_names=np.array(names),
        )
        counts[split] = {
            "n": int(X_split.shape[0]),
            "n_features": int(X_split.shape[1]),
            "classes": {cls: int((y_split == cls).sum()) for cls in sorted(set(y_split))},
        }
        logger.info("simpan %s: %d x %d -> %s", split, *X_split.shape, out)

    schema = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": int(cfg.get("seed", 42)),
        "feature_names": names,
        "n_features": len(names),
        "features": cfg["features"],
        "preprocess": cfg.get("preprocess", {}),
        "data": {
            "include_augmented": include_augmented,
            "exclude_qc_flagged": bool(cfg["data"].get("exclude_qc_flagged", False)),
        },
        "counts": counts,
        "extraction_seconds": round(elapsed, 1),
        "versions": _package_versions(),
        "repo_root": str(REPO_ROOT),
    }
    (features_dir / "feature_schema.json").write_text(
        json.dumps(schema, indent=2), encoding="utf-8"
    )
    logger.info(
        "selesai: %d patch, %d fitur, %.0fs -> %s",
        X.shape[0],
        X.shape[1],
        elapsed,
        features_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
