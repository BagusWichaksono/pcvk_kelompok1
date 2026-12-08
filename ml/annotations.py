"""Parser anotasi XML PASCAL VOC (RDD2020) -> baris tabel objek + validasi."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from ml.utils import get_logger

logger = get_logger("ml.annotations")

# Empat kelas kerusakan pada RDD2020.
CLASSES = ("D00", "D10", "D20", "D40")


@dataclass
class BBox:
    """Satu bounding box berlabel pada sebuah citra."""

    class_id: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    object_index: int

    @property
    def width(self) -> int:
        return self.xmax - self.xmin

    @property
    def height(self) -> int:
        return self.ymax - self.ymin

    @property
    def area(self) -> int:
        return max(self.width, 0) * max(self.height, 0)


@dataclass
class Annotation:
    """Hasil parsing satu file XML anotasi."""

    xml_path: Path
    filename: str
    image_path: Path | None = None
    width: int = 0
    height: int = 0
    depth: int = 0
    objects: list[BBox] = field(default_factory=list)
    # Alasan sampel ditolak (kosong = valid).
    reject_reasons: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.reject_reasons


def _int_text(node: ET.Element | None, default: int = 0) -> int:
    """Ambil teks integer dari elemen XML, aman terhadap nilai kosong/float."""
    if node is None or node.text is None:
        return default
    text = node.text.strip()
    if not text:
        return default
    try:
        return int(float(text))
    except ValueError:
        return default


def parse_xml(xml_path: str | Path, image_dir: str | Path | None = None) -> Annotation:
    """Parse satu XML PASCAL VOC menjadi `Annotation` (tanpa validasi bbox).

    Elemen yang dibaca: `filename`, `size` (width/height/depth), dan setiap
    `object` (`name` + `bndbox` xmin/ymin/xmax/ymax).
    """
    xml_path = Path(xml_path)
    root = ET.parse(xml_path).getroot()

    filename = (root.findtext("filename") or "").strip()
    size = root.find("size")
    ann = Annotation(
        xml_path=xml_path,
        filename=filename,
        width=_int_text(size.find("width") if size is not None else None),
        height=_int_text(size.find("height") if size is not None else None),
        depth=_int_text(size.find("depth") if size is not None else None),
    )

    if image_dir is not None:
        ann.image_path = Path(image_dir) / filename

    for idx, obj in enumerate(root.findall("object")):
        box = obj.find("bndbox")
        if box is None:
            continue
        ann.objects.append(
            BBox(
                class_id=(obj.findtext("name") or "").strip(),
                xmin=_int_text(box.find("xmin")),
                ymin=_int_text(box.find("ymin")),
                xmax=_int_text(box.find("xmax")),
                ymax=_int_text(box.find("ymax")),
                object_index=idx,
            )
        )
    return ann


def validate_annotation(ann: Annotation) -> list[str]:
    """Cek anotasi terhadap gambar aslinya; kembalikan daftar alasan tolak.

    Aturan: gambar harus ada, filename harus sama, bbox harus memenuhi
    xmax > xmin & ymax > ymin, bbox berada di dalam batas citra, dan
    `class_id` termasuk kelas yang didukung.
    """
    reasons: list[str] = []

    if not ann.filename:
        reasons.append("filename kosong")
    elif ann.image_path is None or not ann.image_path.exists():
        reasons.append("gambar tidak ditemukan")
    elif ann.image_path.stem != Path(ann.filename).stem:
        reasons.append("nama file gambar tidak cocok dengan XML")

    if ann.width <= 0 or ann.height <= 0:
        reasons.append("ukuran citra tidak valid")
    elif ann.image_path is not None and ann.image_path.exists():
        from PIL import Image  # pillow tersedia lewat matplotlib

        try:
            with Image.open(ann.image_path) as img:
                real_w, real_h = img.size
            if (real_w, real_h) != (ann.width, ann.height):
                reasons.append(f"ukuran XML {ann.width}x{ann.height} != citra {real_w}x{real_h}")
        except Exception:  # noqa: BLE001 - citra rusak tetap dilaporkan
            reasons.append("citra tidak dapat dibuka")

    if not ann.objects:
        reasons.append("tidak ada objek berlabel")

    for b in ann.objects:
        tag = f"obj{ann.objects.index(b)}"
        if b.class_id not in CLASSES:
            reasons.append(f"{tag}: kelas tidak dikenal ({b.class_id!r})")
        if b.xmax <= b.xmin or b.ymax <= b.ymin:
            reasons.append(f"{tag}: bbox terbalik/kosong")
        elif ann.width > 0 and ann.height > 0:
            if b.xmin < 0 or b.ymin < 0 or b.xmax > ann.width or b.ymax > ann.height:
                reasons.append(f"{tag}: bbox keluar batas citra")
    return reasons


def iter_split_dirs(raw_root: str | Path, splits: tuple[str, ...] = ("train", "test1", "test2")):
    """Iterasi pasangan (split, country, image_dir, xml_dir) pada dataset mentah.

    Struktur RDD2020: `<raw_root>/<split>/<country>/images` dan
    `<raw_root>/<split>/<country>/annotations/xmls`.
    """
    raw_root = Path(raw_root)
    for split in splits:
        split_dir = raw_root / split
        if not split_dir.is_dir():
            continue
        for country_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            yield (
                split,
                country_dir.name,
                country_dir / "images",
                country_dir / "annotations" / "xmls",
            )
