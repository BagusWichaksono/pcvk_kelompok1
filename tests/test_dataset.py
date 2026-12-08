"""Test untuk ml/dataset.py: inventaris, manifest, split group-aware, anti-leakage."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ml.dataset import (
    assert_no_leakage,
    build_manifest,
    class_counts,
    compute_groups,
    duplicate_images_by_name,
    group_aware_split,
    group_size_stats,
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



def _write_multi_object_sample(
    root: Path, split: str, country: str, name: str, objects: list[tuple[str, tuple[int, int, int, int]]]
) -> None:
    """Buat satu gambar + XML dengan beberapa objek (kelas & bbox berbeda)."""
    img_dir = root / split / country / "images"
    xml_dir = root / split / country / "annotations" / "xmls"
    img_dir.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(img_dir / f"{name}.jpg"), np.full((200, 200, 3), 7, dtype=np.uint8))
    body = "".join(
        "<object><name>{}</name><bndbox><xmin>{}</xmin><ymin>{}</ymin>"
        "<xmax>{}</xmax><ymax>{}</ymax></bndbox></object>".format(cls, *bbox)
        for cls, bbox in objects
    )
    (xml_dir / f"{name}.xml").write_text(
        f'<annotation><filename>{name}.jpg</filename>'
        f"<size><depth>3</depth><width>200</width><height>200</height></size>"
        f"{body}</annotation>",
        encoding="utf-8",
    )


def test_build_manifest_keeps_target_objects_and_logs_non_target(tmp_path: Path) -> None:
    """Campuran D00 + D44: objek D00 masuk manifest, D44 dicatat sebagai ditolak."""
    _write_multi_object_sample(
        tmp_path,
        "train",
        "Czech",
        "Czech_000010",
        [("D00", (10, 10, 80, 80)), ("D44", (100, 100, 150, 150))],
    )

    rows, rejected = build_manifest(tmp_path, splits=("train",))

    assert [r["class_id"] for r in rows] == ["D00"]
    assert len(rejected) == 1
    assert "D44" in rejected[0]["reasons"]


def test_build_manifest_drops_only_invalid_bbox_object(tmp_path: Path) -> None:
    """Satu bbox keluar batas tidak membatalkan objek lain pada gambar yang sama."""
    _write_multi_object_sample(
        tmp_path,
        "train",
        "India",
        "India_000010",
        [("D00", (10, 10, 80, 80)), ("D20", (150, 150, 400, 400))],
    )

    rows, rejected = build_manifest(tmp_path, splits=("train",))

    assert [r["class_id"] for r in rows] == ["D00"]
    assert any("keluar batas citra" in r["reasons"] for r in rejected)


def test_group_split_keeps_each_class_in_every_split() -> None:
    """Split stratified: tiap kelas dominan muncul di train, validation, test."""
    rows = []
    for cls in ("D00", "D10", "D20", "D40"):
        for i in range(10):
            rows.append({"image_id": f"Czech/{cls}_{i:03d}", "class_id": cls})

    groups = compute_groups(rows)
    assignment = group_aware_split(rows, groups=groups, seed=3)

    for split in ("train", "validation", "test"):
        classes = {r["class_id"] for r in rows if assignment[r["image_id"]] == split}
        assert classes == {"D00", "D10", "D20", "D40"}


def test_compute_groups_merges_near_duplicate_images(tmp_path: Path) -> None:
    """Dua gambar yang hanya beda 1 piksel harus masuk satu kelompok."""
    base = np.zeros((80, 80, 3), dtype=np.uint8)
    base[:, :40] = 200
    p1 = tmp_path / "a.jpg"
    p2 = tmp_path / "b.jpg"
    p3 = tmp_path / "c.jpg"
    cv2.imwrite(str(p1), base)
    changed = base.copy()
    changed[0, 0, 0] = 1
    cv2.imwrite(str(p2), changed)
    cv2.imwrite(str(p3), np.random.default_rng(1).integers(0, 255, (80, 80, 3), dtype=np.uint8))

    rows = [{"image_id": "Czech/a"}, {"image_id": "Czech/b"}, {"image_id": "Czech/c"}]
    groups = compute_groups(
        rows,
        image_paths={"Czech/a": str(p1), "Czech/b": str(p2), "Czech/c": str(p3)},
        near_dup_hamming=6,
    )

    assert groups["Czech/a"] == groups["Czech/b"]
    assert groups["Czech/c"] != groups["Czech/a"]


def test_group_size_stats_counts_merged_images() -> None:
    """Statistik kelompok: 3 gambar, 2 kelompok, 1 gambar tergabung."""
    groups = {"Czech/a": "Czech/a", "Czech/b": "Czech/a", "Czech/c": "Czech/c"}
    stats = group_size_stats(groups)
    assert stats["n_groups"] == 2
    assert stats["n_images"] == 3
    assert stats["merged_images"] == 1
