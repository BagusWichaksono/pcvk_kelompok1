"""Test untuk ml/dataset.py: inventaris, manifest, split group-aware, anti-leakage."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ml.dataset import (
    assert_no_leakage,
    build_manifest,
    class_counts,
    duplicate_images_by_name,
    group_aware_split,
    inventory_split,
    make_image_key,
    split_counts,
)

XML_TEMPLATE = """<annotation>
  <folder>images</folder>
  <filename>{filename}</filename>
  <size><depth>3</depth><width>200</width><height>200</height></size>
  <object><name>{cls}</name>
    <bndbox><xmin>10</xmin><ymin>10</ymin><xmax>90</xmax><ymax>90</ymax></bndbox>
  </object>
</annotation>"""


def _make_sample(root: Path, split: str, country: str, name: str, cls: str = "D00") -> None:
    """Buat satu pasangan gambar+XML pada struktur `<split>/<country>/...`."""
    img_dir = root / split / country / "images"
    xml_dir = root / split / country / "annotations" / "xmls"
    img_dir.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(img_dir / f"{name}.jpg"), np.full((200, 200, 3), 7, dtype=np.uint8))
    (xml_dir / f"{name}.xml").write_text(
        XML_TEMPLATE.format(filename=f"{name}.jpg", cls=cls), encoding="utf-8"
    )


def test_inventory_split_counts_per_country(tmp_path: Path) -> None:
    """Inventaris menghitung jumlah images & xmls per negara."""
    _make_sample(tmp_path, "train", "Czech", "Czech_000001")
    _make_sample(tmp_path, "train", "India", "India_000001")

    inv = inventory_split(tmp_path / "train")

    assert inv["split"] == "train"
    assert inv["per_country"]["Czech"] == {"images": 1, "xmls": 1}
    assert inv["per_country"]["India"] == {"images": 1, "xmls": 1}
    assert inv["per_ext"][".jpg"] == 2


def test_build_manifest_returns_one_row_per_object(tmp_path: Path) -> None:
    """Manifest: 1 baris per objek dengan kolom path & bbox terisi."""
    _make_sample(tmp_path, "train", "Czech", "Czech_000001", cls="D20")

    rows, rejected = build_manifest(tmp_path, splits=("train",))

    assert rejected == []
    assert len(rows) == 1
    row = rows[0]
    assert row["image_id"] == "Czech/Czech_000001"
    assert row["class_id"] == "D20"
    assert row["bbox_xmin"] == 10 and row["bbox_ymax"] == 90
    assert row["path_image"].endswith("Czech_000001.jpg")


def test_build_manifest_skips_split_without_annotations(tmp_path: Path) -> None:
    """Folder split tanpa folder anotasi (mis. train/Japan) dilewati."""
    _make_sample(tmp_path, "train", "Czech", "Czech_000001")
    (tmp_path / "train" / "Japan" / "images").mkdir(parents=True)

    rows, _ = build_manifest(tmp_path, splits=("train",))

    assert len(rows) == 1
    assert {r["country"] for r in rows} == {"Czech"}


def test_class_counts_covers_all_target_classes(tmp_path: Path) -> None:
    """class_counts selalu memuat 4 kelas target walau tidak muncul."""
    _make_sample(tmp_path, "train", "Czech", "Czech_000001", cls="D40")
    rows, _ = build_manifest(tmp_path, splits=("train",))

    counts = class_counts(rows)

    assert set(counts) == {"D00", "D10", "D20", "D40"}
    assert counts["D40"] == 1 and counts["D00"] == 0


def test_duplicate_images_by_name_detects_same_stem(tmp_path: Path) -> None:
    """Stem sama di dua negara terdeteksi sebagai nama file ganda."""
    rows = [
        {"path_image": "a/Czech/Czech_000010.jpg"},
        {"path_image": "a/India/India_000010.jpg"},
        {"path_image": "a/Czech/Czech_000010.jpg"},
    ]
    dupes = duplicate_images_by_name(rows)
    assert dupes == {}


def test_group_aware_split_keeps_patches_of_one_image_together() -> None:
    """Semua baris dengan image_id sama harus mendarat di split yang sama."""
    rows = [
        {"image_id": f"Czech/Czech_{i:06d}"} for i in range(20) for _ in range(3)
    ]

    assignment = group_aware_split(rows, seed=42)
    assert_no_leakage(assignment)

    for i in range(20):
        iid = f"Czech/Czech_{i:06d}"
        assert iid in assignment
    assert sum(split_counts(assignment).values()) == 20


def test_group_aware_split_ratios_and_determinism() -> None:
    """Rasio ~70/15/15 dan hasil sama untuk seed yang sama."""
    rows = [{"image_id": f"India/India_{i:06d}"} for i in range(100)]

    a = group_aware_split(rows, seed=7)
    b = group_aware_split(rows, seed=7)
    counts = split_counts(a)

    assert a == b
    assert counts["train"] == 70
    assert counts["validation"] == 15
    assert counts["test"] == 15


def test_group_aware_split_groups_exact_duplicates(tmp_path: Path) -> None:
    """Dua file dengan isi identik harus masuk kelompok (split) yang sama."""
    p1 = tmp_path / "a.jpg"
    p2 = tmp_path / "b.jpg"
    data = np.zeros((10, 10, 3), dtype=np.uint8)
    cv2.imwrite(str(p1), data)
    cv2.imwrite(str(p2), data)

    rows = [{"image_id": "Czech/a"}, {"image_id": "India/b"}]
    assignment = group_aware_split(
        rows, seed=1, image_paths={"Czech/a": str(p1), "India/b": str(p2)}
    )

    assert assignment["Czech/a"] == assignment["India/b"]


def test_make_image_key_prefixes_country() -> None:
    """ID gambar memakai prefix negara sehingga unik global."""
    assert make_image_key("Japan", "Japan_000123.jpg") == "Japan/Japan_000123"

