"""CLI pipeline dataset (T03-T09): inventaris, manifest, validasi, split, crop.

Jalankan dari root repo:
    python -m ml.prepare_dataset                 # semua tahap
    python -m ml.prepare_dataset --stage manifest
    python -m ml.prepare_dataset --stage split
    python -m ml.prepare_dataset --stage patch

Kebijakan penting (sesuai Rencana FASE B):
- Label di luar D00/D10/D20/D40 dibuang PER OBJEK, gambar tetap dipakai bila
  masih punya objek target.
- Split 70/15/15 dilakukan per KELOMPOK gambar (image_id + duplikat) sebelum
  cropping, sehingga patch dari gambar yang sama tidak tersebar antar split.
- Patch di-resize dengan mempertahankan rasio aspek + padding (letterbox).
- Augmentasi hanya untuk split train (dapat dimatikan lewat config).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from ml import dataset as ds
from ml import preprocessing as prep
from ml.utils import (
    ensure_dir,
    get_logger,
    load_config,
    read_csv,
    rel_to_root,
    resolve_path,
    set_seed,
    write_csv,
)

logger = get_logger("ml.prepare_dataset")

MANIFEST_DIR = "archive/manifests"


def _manifest_image_paths(rows: list[dict[str, object]]) -> dict[str, str]:
    """Peta image_id -> path gambar (unik, untuk hashing exact-duplicate)."""
    paths: dict[str, str] = {}
    for r in rows:
        paths.setdefault(str(r["image_id"]), str(resolve_path(str(r["path_image"]))))
    return paths


def stage_manifest(cfg: dict) -> tuple[list[dict], list[dict]]:
    """T03/T04/T06/T07: inventaris -> manifest anotasi + rejected_samples.csv."""
    raw_root = resolve_path(cfg["data"]["raw_dir"])
    raw_splits = tuple(cfg["data"].get("raw_splits") or cfg["data"].get("splits", ["train"]))
    logger.info("membaca dataset mentah: %s (split: %s)", raw_root, ", ".join(raw_splits))

    inventory = ds.inventory_rows(raw_root, splits=raw_splits)
    write_csv(f"{MANIFEST_DIR}/inventory.csv", inventory, ds.INVENTORY_FIELDS)
    for row in inventory:
        logger.info(
            "inventaris %s/%s: %s gambar, %s XML",
            row["split"],
            row["country"],
            row["images"],
            row["xmls"],
        )

    rows, rejected = ds.build_manifest(raw_root, splits=raw_splits)
    write_csv(f"{MANIFEST_DIR}/annotations.csv", rows, ds.MANIFEST_FIELDS)
    write_csv(f"{MANIFEST_DIR}/rejected_samples.csv", rejected, ds.REJECTED_FIELDS)

    counts = ds.class_counts(rows)
    logger.info("manifest: %d objek target, %d baris ditolak", len(rows), len(rejected))
    logger.info("objek per kelas: %s", counts)
    logger.info("gambar unik dengan objek target: %d", len(ds.image_object_counts(rows)))
    per_country = {}
    for r in rows:
        per_country.setdefault(str(r["country"]), set()).add(str(r["image_id"]))
    logger.info(
        "gambar unik per negara: %s",
        {c: len(v) for c, v in sorted(per_country.items())},
    )
    return rows, rejected


def stage_split(rows: list[dict], cfg: dict) -> tuple[dict[str, str], dict[str, str]]:
    """T08: split group-aware per kelompok gambar -> archive/manifests/splits.csv."""
    ratios = cfg["data"].get("split_ratios", {})
    near_dup = int(cfg["data"].get("near_dup_hamming", 0))
    image_paths = _manifest_image_paths(rows)

    started = time.time()
    groups = ds.compute_groups(rows, image_paths=image_paths, near_dup_hamming=near_dup)
    logger.info(
        "kelompok gambar: %s (near-dup hamming=%d, %.1fs)",
        ds.group_size_stats(groups),
        near_dup,
        time.time() - started,
    )

    assignment = ds.group_aware_split(
        rows,
        train_ratio=float(ratios.get("train", 0.70)),
        val_ratio=float(ratios.get("validation", 0.15)),
        seed=int(cfg.get("seed", 42)),
        groups=groups,
    )
    ds.assert_no_leakage(assignment)
    ds.assert_no_group_leakage(groups, assignment)

    split_rows = [
        {"image_id": iid, "group_id": group_id, "split": assignment[iid]}
        for iid, group_id in sorted(groups.items())
    ]
    write_csv(f"{MANIFEST_DIR}/splits.csv", split_rows, ds.SPLIT_FIELDS)
    logger.info("gambar per split: %s", ds.split_counts(assignment))

    # Audit objek per kelas per split (T08 langkah 5).
    for split in ("train", "validation", "test"):
        subset = [r for r in rows if assignment.get(str(r["image_id"])) == split]
        logger.info("objek %-10s: %s", split, ds.class_counts(subset))
    return assignment, groups


def stage_patches(
    rows: list[dict],
    assignment: dict[str, str],
    cfg: dict,
    rejected: list[dict] | None = None,
) -> list[dict]:
    """T09: crop patch per bbox -> archive/processed/patches/<split>/<class>/."""
    patch_size = int(cfg["preprocess"]["patch_size"])
    padding = float(cfg["preprocess"].get("bbox_padding", prep.DEFAULT_PADDING))
    min_side = int(cfg["preprocess"].get("min_bbox_side", 0))
    augment_train = bool(cfg["preprocess"].get("augment_train", True))
    patches_root = resolve_path(cfg["data"]["patches_dir"])
    classes = list(cfg["data"]["classes"])
    for split in ("train", "validation", "test"):
        for cls in classes:
            ensure_dir(patches_root / split / cls)

    out_rows: list[dict] = []
    if rejected is None:
        existing = Path(MANIFEST_DIR) / "rejected_samples.csv"
        rejected = read_csv(existing) if existing.is_file() else []
    crop_rejected: list[dict] = list(rejected)
    failed = 0
    started = time.time()
    cached_path: Path | None = None
    cached_image = None

    for index, row in enumerate(rows, start=1):
        image_id = str(row["image_id"])
        split = assignment.get(image_id)
        if split is None:
            continue
        cls = str(row["class_id"])
        bbox = (
            int(row["bbox_xmin"]),
            int(row["bbox_ymin"]),
            int(row["bbox_xmax"]),
            int(row["bbox_ymax"]),
        )
        bbox_w, bbox_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if min_side and min(bbox_w, bbox_h) < min_side:
            crop_rejected.append(
                {
                    "split": split,
                    "country": row["country"],
                    "filename": Path(str(row["path_image"])).name,
                    "path_xml": row["path_xml"],
                    "reasons": (
                        f"obj{row['object_index']}: bbox terlalu kecil "
                        f"({bbox_w}x{bbox_h} < {min_side}px) - tidak di-crop"
                    ),
                }
            )
            continue

        image_path = resolve_path(str(row["path_image"]))
        try:
            if image_path != cached_path:
                cached_image = prep.load_image(image_path)
                cached_path = image_path
            assert cached_image is not None
            patch = prep.resize_patch(
                prep.crop_bbox(cached_image, bbox, padding=padding), patch_size
            )
        except (FileNotFoundError, ValueError) as exc:
            failed += 1
            logger.warning("gagal crop %s: %s", image_path, exc)
            continue

        stem = prep.patch_filename(image_id, int(row["object_index"])).removesuffix(".jpg")
        target = patches_root / split / cls / f"{stem}.jpg"
        prep.save_patch(patch, target)
        out_rows.append(_patch_row(target, split, row, patch_size, is_augmented=False))

        # Augmentasi hanya untuk split train agar evaluasi tidak terkontaminasi.
        if augment_train and split == "train":
            for tag, aug in prep.make_augmentations(patch).items():
                aug_target = patches_root / split / cls / f"{stem}_{tag}.jpg"
                prep.save_patch(aug, aug_target)
                out_rows.append(
                    _patch_row(aug_target, split, row, patch_size, is_augmented=True)
                )

        if index % 5000 == 0:
            logger.info(
                "progres crop: %d/%d objek (%.0fs)", index, len(rows), time.time() - started
            )

    write_csv(f"{MANIFEST_DIR}/patches.csv", out_rows, prep.PATCH_FIELDS)
    write_csv(f"{MANIFEST_DIR}/rejected_samples.csv", crop_rejected, ds.REJECTED_FIELDS)
    logger.info(
        "patch tersimpan: %d (dasar: %d, augmentasi: %d, gagal: %d) dalam %.0fs",
        len(out_rows),
        sum(1 for r in out_rows if not int(r["is_augmented"])),
        sum(1 for r in out_rows if int(r["is_augmented"])),
        failed,
        time.time() - started,
    )

    paths = [r["patch_path"] for r in out_rows]
    missing = [p for p in paths if not resolve_path(p).is_file()]
    if len(paths) != len(set(paths)):
        raise AssertionError("nama file patch tidak unik")
    if missing:
        raise AssertionError(f"{len(missing)} patch tercatat tetapi tidak ada di disk")
    return out_rows


def _patch_row(target: Path, split: str, row: dict, size: int, is_augmented: bool) -> dict:
    """Susun satu baris metadata patch untuk patches.csv."""
    return {
        "patch_path": rel_to_root(target),
        "split": split,
        "class_id": row["class_id"],
        "country": row["country"],
        "source_image_id": row["image_id"],
        "object_index": row["object_index"],
        "bbox_xmin": row["bbox_xmin"],
        "bbox_ymin": row["bbox_ymin"],
        "bbox_xmax": row["bbox_xmax"],
        "bbox_ymax": row["bbox_ymax"],
        "patch_width": size,
        "patch_height": size,
        "is_augmented": int(is_augmented),
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point CLI; `--stage all` menjalankan manifest -> split -> patch."""
    parser = argparse.ArgumentParser(description="Pipeline dataset RDD2020 (Fase B)")
    parser.add_argument(
        "--stage",
        choices=["all", "manifest", "split", "patch"],
        default="all",
        help="tahap yang dijalankan",
    )
    args = parser.parse_args(argv)

    cfg = load_config()
    set_seed(int(cfg.get("seed", 42)))

    rows, rejected = stage_manifest(cfg)
    if args.stage == "manifest":
        return 0
    assignment, _groups = stage_split(rows, cfg)
    if args.stage == "split":
        return 0
    stage_patches(rows, assignment, cfg, rejected=rejected)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
