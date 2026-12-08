"""CLI pipeline dataset (T03-T09): manifest, validasi, split, crop patch.

Jalankan dari root repo:
    python -m ml.prepare_dataset            # semua tahap
    python -m ml.prepare_dataset --stage split
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ml import dataset as ds
from ml import preprocessing as prep
from ml.utils import (
    ensure_dir,
    get_logger,
    load_config,
    rel_to_root,
    resolve_path,
    set_seed,
    write_csv,
)

logger = get_logger("ml.prepare_dataset")


def _manifest_image_paths(rows: list[dict[str, object]]) -> dict[str, str]:
    """Peta image_id -> path gambar (unik, untuk hashing exact-duplicate)."""
    paths: dict[str, str] = {}
    for r in rows:
        paths.setdefault(str(r["image_id"]), str(resolve_path(str(r["path_image"]))))
    return paths


def stage_manifest(cfg: dict) -> tuple[list[dict], list[dict]]:
    """T03/T04/T06/T07: inventaris -> manifest anotasi + rejected_samples.csv."""
    raw_root = resolve_path(cfg["data"]["raw_dir"])
    logger.info("membaca dataset mentah: %s", raw_root)
    rows, rejected = ds.build_manifest(raw_root, splits=tuple(cfg["data"]["splits"]))

    write_csv("archive/manifests/annotations.csv", rows, ds.MANIFEST_FIELDS)
    write_csv("archive/manifests/rejected_samples.csv", rejected, ds.REJECTED_FIELDS)
    logger.info("manifest: %d objek, %d sampel ditolak", len(rows), len(rejected))

    counts = ds.class_counts(rows)
    logger.info("jumlah objek per kelas: %s", counts)
    logger.info("citra unik dengan objek valid: %d", len(ds.image_object_counts(rows)))
    dupes = ds.duplicate_images_by_name(rows)
    if dupes:
        logger.warning(
            "%d nama file gambar dipakai di >1 negara (contoh: %s) -- "
            "aman karena image_id sudah berprefix negara",
            len(dupes),
            list(dupes)[:3],
        )
    return rows, rejected


def stage_split(rows: list[dict], cfg: dict) -> dict[str, str]:
    """T08: split group-aware per image_id -> archive/manifests/splits.csv."""
    assignment = ds.group_aware_split(
        rows,
        train_ratio=0.70,
        val_ratio=0.15,
        seed=int(cfg.get("seed", 42)),
        image_paths=_manifest_image_paths(rows),
    )
    ds.assert_no_leakage(assignment)
    split_rows = [{"image_id": k, "split": v} for k, v in sorted(assignment.items())]
    write_csv("archive/manifests/splits.csv", split_rows, ds.SPLIT_FIELDS)
    logger.info("split image_id: %s", ds.split_counts(assignment))
    return assignment


def stage_patches(rows: list[dict], assignment: dict[str, str], cfg: dict) -> list[dict]:
    """T09: crop patch per bbox -> archive/processed/patches/<split>/<class>/."""
    patch_size = int(cfg["preprocess"]["patch_size"])
    patches_root = resolve_path(cfg["data"]["patches_dir"])
    for split in ("train", "validation", "test"):
        for cls in cfg["data"]["classes"]:
            ensure_dir(patches_root / split / cls)

    out_rows: list[dict] = []
    failed = 0
    for row in rows:
        split = assignment.get(str(row["image_id"]))
        if split is None:
            continue
        try:
            image = prep.load_image(resolve_path(str(row["path_image"])))
            bbox = (
                int(row["bbox_xmin"]),
                int(row["bbox_ymin"]),
                int(row["bbox_xmax"]),
                int(row["bbox_ymax"]),
            )
            patch = prep.resize_patch(prep.crop_bbox(image, bbox), patch_size)
        except (FileNotFoundError, ValueError) as exc:
            failed += 1
            logger.warning("gagal crop %s: %s", row["path_image"], exc)
            continue

        cls = str(row["class_id"])
        name = prep.patch_filename(str(row["image_id"]), int(row["object_index"])).removesuffix(".jpg")
        target = patches_root / split / cls / f"{name}.jpg"
        prep.save_patch(patch, target)
        out_rows.append(_patch_row(target, split, row, patch_size, is_augmented=False))

        # Augmentasi hanya untuk split train agar evaluasi tidak terkontaminasi.
        if split == "train":
            for tag, aug in prep.make_augmentations(patch).items():
                aug_target = patches_root / split / cls / prep.patch_filename(
                    str(row["image_id"]), int(row["object_index"]), tag
                )
                prep.save_patch(aug, aug_target)
                out_rows.append(
                    _patch_row(aug_target, split, row, patch_size, is_augmented=True)
                )

    write_csv("archive/manifests/patches.csv", out_rows, prep.PATCH_FIELDS)
    logger.info("patch tersimpan: %d (gagal: %d)", len(out_rows), failed)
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

    rows, _ = stage_manifest(cfg)
    if args.stage == "manifest":
        return 0
    assignment = stage_split(rows, cfg)
    if args.stage == "split":
        return 0
    stage_patches(rows, assignment, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
