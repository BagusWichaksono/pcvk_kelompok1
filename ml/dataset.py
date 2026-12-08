"""Pembacaan dataset RDD2020: inventaris, manifest, dan split group-aware."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from pathlib import Path

from ml.annotations import CLASSES, iter_split_dirs, parse_xml, validate_annotation
from ml.utils import get_logger, rel_to_root

logger = get_logger("ml.dataset")

IMAGE_EXTS = (".jpg", ".jpeg", ".png")

# Header kolom manifest anotasi (dipakai bersama oleh CSV & modul lain).
MANIFEST_FIELDS = [
    "image_id",
    "split",
    "country",
    "path_image",
    "path_xml",
    "class_id",
    "bbox_xmin",
    "bbox_ymin",
    "bbox_xmax",
    "bbox_ymax",
    "width",
    "height",
    "object_index",
]

# Header CSV hasil validasi (T06) dan split (T08).
REJECTED_FIELDS = ["split", "country", "filename", "path_xml", "reasons"]
SPLIT_FIELDS = ["image_id", "split"]


def source_image_id(filename: str) -> str:
    """ID sumber citra = nama file tanpa ekstensi (dipakai untuk group split)."""
    return Path(filename).stem


def make_image_key(country: str, filename: str) -> str:
    """ID unik global citra = `<country>/<stem>`.

    RDD2020 memberi nama file per negara (Czech_000010, India_000010, ...),
    jadi stem saja bisa bentrok; prefix negara menjaga ID tetap unik.
    """
    return f"{country}/{Path(filename).stem}"



def find_image(image_dir: Path, filename: str) -> Path | None:
    """Cari file gambar untuk `filename` (cocokkan case-insensitive ekstensi)."""
    direct = image_dir / filename
    if direct.exists():
        return direct
    stem = Path(filename).stem
    for ext in IMAGE_EXTS:
        candidate = image_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def inventory_split(split_dir: Path) -> dict[str, object]:
    """Inventaris satu folder split: jumlah file per negara & per ekstensi."""
    per_country: dict[str, dict[str, int]] = {}
    per_ext: dict[str, int] = {}
    for country_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        images_dir = country_dir / "images"
        xml_dir = country_dir / "annotations" / "xmls"
        n_img = n_xml = 0
        if images_dir.is_dir():
            for f in images_dir.iterdir():
                if f.is_file():
                    n_img += 1
                    ext = f.suffix.lower()
                    per_ext[ext] = per_ext.get(ext, 0) + 1
        if xml_dir.is_dir():
            n_xml = sum(1 for f in xml_dir.iterdir() if f.is_file())
        per_country[country_dir.name] = {"images": n_img, "xmls": n_xml}
    return {"split": split_dir.name, "per_country": per_country, "per_ext": per_ext}



def build_manifest(
    raw_root: Path,
    splits: tuple[str, ...] = ("train",),
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Bangun tabel manifest (satu baris per objek) + daftar sampel ditolak.

    Hanya folder yang punya anotasi XML yang diolah (test1/test2 RDD2020 tidak
    menyertakan ground-truth, jadi otomatis terlewat).
    """
    rows: list[dict[str, object]] = []
    rejected: list[dict[str, object]] = []

    for split, country, image_dir, xml_dir in iter_split_dirs(raw_root, splits):
        if not xml_dir.is_dir():
            logger.info("lewati %s/%s: tidak ada folder anotasi", split, country)
            continue
        for xml_path in sorted(xml_dir.glob("*.xml")):
            ann = parse_xml(xml_path, image_dir=image_dir)
            ann.reject_reasons = validate_annotation(ann)
            if not ann.is_valid:
                rejected.append(
                    {
                        "split": split,
                        "country": country,
                        "filename": ann.filename,
                        "path_xml": rel_to_root(xml_path),
                        "reasons": "; ".join(ann.reject_reasons),
                    }
                )
                continue
            assert ann.image_path is not None  # dijamin oleh validate_annotation
            for b in ann.objects:
                rows.append(
                    {
                        "image_id": make_image_key(country, ann.filename),
                        "split": split,
                        "country": country,
                        "path_image": rel_to_root(ann.image_path),
                        "path_xml": rel_to_root(xml_path),
                        "class_id": b.class_id,
                        "bbox_xmin": b.xmin,
                        "bbox_ymin": b.ymin,
                        "bbox_xmax": b.xmax,
                        "bbox_ymax": b.ymax,
                        "width": ann.width,
                        "height": ann.height,
                        "object_index": b.object_index,
                    }
                )
    return rows, rejected


def duplicate_image_ids(rows: list[dict[str, object]]) -> dict[str, int]:
    """Hitung berapa kali tiap image_id muncul (deteksi duplikat antar negara)."""
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[str(r["image_id"])] += 1
    return {k: v for k, v in counts.items() if v > 1}


def image_object_counts(rows: list[dict[str, object]]) -> dict[str, int]:
    """Jumlah objek per CITRA (bukan duplikat) -> dipakai untuk cek gambar ganda."""
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[str(r["path_image"])] += 1
    return dict(counts)


def duplicate_images_by_name(rows: list[dict[str, object]]) -> dict[str, list[str]]:
    """Deteksi nama file gambar yang sama di lebih dari satu negara.

    RDD2020 memakai penomoran per negara, jadi `Czech_000010.jpg` dan
    `India_000010.jpg` punya stem sama. Hasil: stem -> daftar path gambar.
    """
    by_stem: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        p = str(r["path_image"])
        by_stem[Path(p).stem].add(p)
    return {stem: sorted(paths) for stem, paths in by_stem.items() if len(paths) > 1}



def file_digest(path: Path, chunk: int = 1 << 20) -> str:
    """Hash isi file (SHA-1) untuk deteksi exact-duplicate antar gambar."""
    h = hashlib.sha1()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def class_counts(rows: list[dict[str, object]]) -> dict[str, int]:
    """Hitung jumlah objek per kelas (D00/D10/D20/D40)."""
    counts = {c: 0 for c in CLASSES}
    for r in rows:
        counts[str(r["class_id"])] = counts.get(str(r["class_id"]), 0) + 1
    return counts




def group_aware_split(
    rows: list[dict[str, object]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    image_paths: dict[str, str] | None = None,
) -> dict[str, str]:
    """Split per image_id (bukan per patch) supaya tidak ada leakage.

    Kelompok = image_id + hash isi file (exact-duplicate digabung ke kelompok
    yang sama). Rasio dihitung dari jumlah kelompok, lalu tiap kelompok utuh
    masuk ke satu split.
    """
    # 1. Kelompokkan image_id berdasarkan hash isi (fallback: per image_id).
    groups: dict[str, set[str]] = {}
    for r in rows:
        iid = str(r["image_id"])
        key = iid
        if image_paths and iid in image_paths:
            key = f"hash:{file_digest(Path(image_paths[iid]))}"
        groups.setdefault(key, set()).add(iid)

    # 2. Urutkan deterministik lalu acak dengan seed agar reproducible.
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)

    n = len(keys)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    n_train = min(max(n_train, 1), n) if n else 0
    n_val = min(max(n_val, 1), max(n - n_train, 0))

    assignment: dict[str, str] = {}
    for i, key in enumerate(keys):
        if i < n_train:
            target = "train"
        elif i < n_train + n_val:
            target = "validation"
        else:
            target = "test"
        for iid in groups[key]:
            assignment[iid] = target
    return assignment


def assert_no_leakage(assignment: dict[str, str]) -> None:
    """Pastikan satu image_id hanya muncul di satu split (syarat T08)."""
    seen: dict[str, str] = {}
    for iid, split in assignment.items():
        if iid in seen and seen[iid] != split:
            raise AssertionError(f"leakage: {iid} ada di {seen[iid]} dan {split}")
        seen[iid] = split


def split_counts(assignment: dict[str, str]) -> dict[str, int]:
    """Hitung jumlah image_id per split."""
    counts = {"train": 0, "validation": 0, "test": 0}
    for split in assignment.values():
        counts[split] = counts.get(split, 0) + 1
    return counts
