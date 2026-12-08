"""Test untuk ml/annotations.py: parsing XML, multi-objek, dan validasi bbox."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml.annotations import BBox, parse_xml, partition_objects, validate_annotation

XML_TEMPLATE = """<annotation>
  <folder>images</folder>
  <filename>{filename}</filename>
  <size><depth>3</depth><width>{w}</width><height>{h}</height></size>
  {objects}
</annotation>"""

OBJECT_TEMPLATE = """<object>
    <name>{name}</name>
    <bndbox><xmin>{xmin}</xmin><ymin>{ymin}</ymin><xmax>{xmax}</xmax><ymax>{ymax}</ymax></bndbox>
  </object>"""


def _write_xml(tmp_path: Path, filename: str, objects: str, w: int = 600, h: int = 600) -> Path:
    """Tulis file XML anotasi sementara dan kembalikan path-nya."""
    p = tmp_path / "xmls" / f"{Path(filename).stem}.xml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(XML_TEMPLATE.format(filename=filename, w=w, h=h, objects=objects), encoding="utf-8")
    return p


def _make_image(tmp_path: Path, filename: str) -> Path:
    """Buat citra JPEG kosong berukuran 600x600 via OpenCV."""
    import cv2
    import numpy as np

    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    path = img_dir / filename
    cv2.imwrite(str(path), np.zeros((600, 600, 3), dtype=np.uint8))
    return path


def test_parse_xml_multi_object(tmp_path: Path) -> None:
    """XML dengan 2 objek harus menghasilkan 2 BBox dengan kelas benar."""
    objects = OBJECT_TEMPLATE.format(name="D00", xmin=10, ymin=20, xmax=110, ymax=220) + \
        OBJECT_TEMPLATE.format(name="D40", xmin=100, ymin=100, xmax=200, ymax=180)
    xml = _write_xml(tmp_path, "Czech_000001.jpg", objects)

    ann = parse_xml(xml)

    assert ann.filename == "Czech_000001.jpg"
    assert (ann.width, ann.height, ann.depth) == (600, 600, 3)
    assert [b.class_id for b in ann.objects] == ["D00", "D40"]
    assert [b.object_index for b in ann.objects] == [0, 1]
    assert ann.objects[0].area == 100 * 200


def test_parse_xml_without_object(tmp_path: Path) -> None:
    """XML tanpa elemen object -> daftar objek kosong."""
    xml = _write_xml(tmp_path, "Czech_000002.jpg", "")
    ann = parse_xml(xml)
    assert ann.objects == []


def test_validate_rejects_unknown_class(tmp_path: Path) -> None:
    """Gambar tanpa objek target (hanya D44) ditolak, labelnya dicatat."""
    _make_image(tmp_path, "Czech_000003.jpg")
    objects = OBJECT_TEMPLATE.format(name="D44", xmin=10, ymin=10, xmax=60, ymax=60)
    xml = _write_xml(tmp_path, "Czech_000003.jpg", objects)
    ann = parse_xml(xml, image_dir=tmp_path / "images")

    reasons = validate_annotation(ann)

    assert any("tidak ada objek kelas target" in r for r in reasons)
    assert any("D44" in r for r in reasons)


def test_validate_keeps_image_with_mixed_target_and_non_target(tmp_path: Path) -> None:
    """Gambar dengan D00 + D44 tetap valid; hanya objek non-target yang dibuang."""
    _make_image(tmp_path, "Czech_000007.jpg")
    objects = (
        OBJECT_TEMPLATE.format(name="D00", xmin=10, ymin=10, xmax=80, ymax=80)
        + OBJECT_TEMPLATE.format(name="D44", xmin=100, ymin=100, xmax=180, ymax=180)
    )
    xml = _write_xml(tmp_path, "Czech_000007.jpg", objects)
    ann = parse_xml(xml, image_dir=tmp_path / "images")

    assert validate_annotation(ann) == []
    target, non_target = partition_objects(ann)
    assert [b.class_id for b in target] == ["D00"]
    assert [b.class_id for b in non_target] == ["D44"]


def test_validate_rejects_out_of_bounds_bbox(tmp_path: Path) -> None:
    """bbox yang melewati batas citra harus ditolak."""
    _make_image(tmp_path, "Czech_000004.jpg")
    objects = OBJECT_TEMPLATE.format(name="D00", xmin=500, ymin=500, xmax=900, ymax=900)
    xml = _write_xml(tmp_path, "Czech_000004.jpg", objects)
    ann = parse_xml(xml, image_dir=tmp_path / "images")

    reasons = validate_annotation(ann)

    assert any("keluar batas citra" in r for r in reasons)


def test_validate_rejects_inverted_bbox(tmp_path: Path) -> None:
    """xmax <= xmin atau ymax <= ymin harus ditolak."""
    _make_image(tmp_path, "Czech_000005.jpg")
    objects = OBJECT_TEMPLATE.format(name="D10", xmin=200, ymin=200, xmax=150, ymax=100)
    xml = _write_xml(tmp_path, "Czech_000005.jpg", objects)
    ann = parse_xml(xml, image_dir=tmp_path / "images")

    reasons = validate_annotation(ann)

    assert any("terbalik/kosong" in r for r in reasons)


def test_validate_accepts_valid_sample(tmp_path: Path) -> None:
    """Sampel valid -> tidak ada alasan penolakan."""
    _make_image(tmp_path, "Czech_000006.jpg")
    objects = OBJECT_TEMPLATE.format(name="D20", xmin=10, ymin=10, xmax=90, ymax=120)
    xml = _write_xml(tmp_path, "Czech_000006.jpg", objects)
    ann = parse_xml(xml, image_dir=tmp_path / "images")

    assert validate_annotation(ann) == []
    assert ann.is_valid


def test_bbox_dimensions() -> None:
    """Properti width/height/area BBox dihitung dari koordinat."""
    b = BBox(class_id="D40", xmin=10, ymin=20, xmax=40, ymax=60, object_index=0)
    assert (b.width, b.height, b.area) == (30, 40, 1200)


@pytest.mark.parametrize("filename", ["India_000010.jpg", "Japan_000010.jpg"])
def test_make_image_key_is_unique_across_countries(filename: str) -> None:
    """image_id harus berprefix negara agar tidak bentrok antar negara."""
    from ml.dataset import make_image_key

    country = filename.split("_")[0]
    assert make_image_key(country, filename) == f"{country}/{Path(filename).stem}"
