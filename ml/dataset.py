"""Pembacaan dataset RDD2020: inventaris, manifest, dan split group-aware."""

from __future__ import annotations

import hashlib
import random
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from ml.annotations import (
    CLASSES,
    bbox_reason,
    iter_split_dirs,
    parse_xml,
    partition_objects,
    validate_image,
)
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
SPLIT_FIELDS = ["image_id", "group_id", "split"]
INVENTORY_FIELDS = ["split", "country", "images", "xmls"]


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


def inventory_rows(raw_root: str | Path, splits: tuple[str, ...] = ("train", "test1", "test2")):
    """Baris inventaris (split, country, images, xmls) untuk T04."""
    rows: list[dict[str, object]] = []
    for split in splits:
        split_dir = Path(raw_root) / split
        if not split_dir.is_dir():
            continue
        inv = inventory_split(split_dir)
        for country, counts in inv["per_country"].items():
            rows.append(
                {
                    "split": split,
                    "country": country,
                    "images": counts["images"],
                    "xmls": counts["xmls"],
                }
            )
    return rows


def build_manifest(
    raw_root: Path,
    splits: tuple[str, ...] = ("train",),
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Bangun tabel manifest (satu baris per OBJEK TARGET) + daftar sampel ditolak.

    Kebijakan penolakan (T05/T06):
    - Masalah tingkat gambar (gambar hilang, ukuran XML beda, XML rusak, tanpa
      objek target) -> seluruh gambar ditolak, dicatat di `rejected`.
    - Objek berlabel di luar D00/D10/D20/D40 atau bbox tidak valid -> hanya
      objek itu yang dilewati; sisa objek valid pada gambar yang sama tetap
      masuk manifest. Penolakan per objek tetap dicatat di `rejected`.

    Hanya folder yang punya anotasi XML yang diolah (test1/test2 RDD2020 tidak
    menyertakan ground-truth, jadi otomatis terlewat).
    """
    rows: list[dict[str, object]] = []
    rejected: list[dict[str, object]] = []

    def reject(country: str, split: str, filename: str, xml_path: Path, reason: str) -> None:
        rejected.append(
            {
                "split": split,
                "country": country,
                "filename": filename,
                "path_xml": rel_to_root(xml_path),
                "reasons": reason,
            }
        )

    for split, country, image_dir, xml_dir in iter_split_dirs(raw_root, splits):
        if not xml_dir.is_dir():
            logger.info("lewati %s/%s: tidak ada folder anotasi", split, country)
            continue
        for xml_path in sorted(xml_dir.glob("*.xml")):
            try:
                ann = parse_xml(xml_path, image_dir=image_dir)
            except ET.ParseError as exc:
                reject(country, split, f"{xml_path.stem}.jpg", xml_path, f"XML rusak: {exc}")
                continue

            image_reasons = validate_image(ann)
            if image_reasons:
                reject(country, split, ann.filename, xml_path, "; ".join(image_reasons))
                continue

            assert ann.image_path is not None  # dijamin validate_image
            target, non_target = partition_objects(ann)

            for b in non_target:
                reject(
                    country,
                    split,
                    ann.filename,
                    xml_path,
                    f"obj{b.object_index}: label non-target ({b.class_id}) - objek dilewati",
                )

            for b in target:
                reason = bbox_reason(b, ann.width, ann.height)
                if reason:
                    reject(
                        country,
                        split,
                        ann.filename,
                        xml_path,
                        f"obj{b.object_index}: {reason} - objek dilewati",
                    )
                    continue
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


def perceptual_hash(path: str | Path, hash_size: int = 8) -> int | None:
    """dHash 64-bit dari citra (perbedaan kecerahan piksel bersebelahan).

    Dipakai untuk mendeteksi gambar yang (hampir) sama, misalnya frame
    berurutan dari video RDD2020. Kembalikan None bila citra gagal dibaca.
    """
    import cv2
    import numpy as np

    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    packed = np.packbits(diff.reshape(-1))
    return int.from_bytes(packed.tobytes(), "big")


def class_counts(rows: list[dict[str, object]]) -> dict[str, int]:
    """Hitung jumlah objek per kelas (D00/D10/D20/D40)."""
    counts = {c: 0 for c in CLASSES}
    for r in rows:
        counts[str(r["class_id"])] = counts.get(str(r["class_id"]), 0) + 1
    return counts


class _UnionFind:
    """Union-find sederhana untuk menggabungkan gambar duplikat/near-duplikat."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def add(self, x: str) -> None:
        self.parent.setdefault(x, x)

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # kompresi jalur
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def compute_groups(
    rows: list[dict[str, object]],
    image_paths: dict[str, str] | None = None,
    near_dup_hamming: int = 0,
) -> dict[str, str]:
    """Kelompokkan image_id yang duplikat (dan near-duplikat) sebelum split.

    - Exact-duplicate: SHA-1 isi file identik (bila `image_paths` diberikan).
    - Near-duplicate: dHash 64-bit dengan jarak Hamming <= `near_dup_hamming`
      (0 = nonaktif). Kandidat dicari lewat potongan 16-bit agar cepat.
    - Tanpa informasi gambar, setiap image_id menjadi kelompoknya sendiri.

    Nilai balik: `image_id -> group_id` (group_id = image_id terkecil di grup).
    """
    uf = _UnionFind()
    for r in rows:
        uf.add(str(r["image_id"]))

    if not image_paths:
        return {iid: uf.find(iid) for iid in uf.parent}

    # 1) Exact-duplicate berdasarkan hash isi file.
    by_digest: dict[str, list[str]] = defaultdict(list)
    for iid in uf.parent:
        path = image_paths.get(iid)
        if not path:
            continue
        try:
            by_digest[file_digest(Path(path))].append(iid)
        except OSError as exc:  # pragma: no cover - file hilang tak terduga
            logger.warning("gagal hash %s: %s", path, exc)
    for ids in by_digest.values():
        for iid in ids[1:]:
            uf.union(ids[0], iid)

    # 2) Near-duplicate berdasarkan dHash (opsional).
    if near_dup_hamming > 0:
        hashes: dict[str, int] = {}
        for iid in uf.parent:
            path = image_paths.get(iid)
            if not path:
                continue
            value = perceptual_hash(path)
            if value is not None:
                hashes[iid] = value

        # Kandidat: gambar yang berbagi potongan 16-bit hash yang sama.
        buckets: dict[tuple[int, int], list[str]] = defaultdict(list)
        for iid, value in hashes.items():
            for chunk in range(4):
                part = (value >> (chunk * 16)) & 0xFFFF
                buckets[(chunk, part)].append(iid)
        compared: set[tuple[str, str]] = set()
        for ids in buckets.values():
            if len(ids) < 2 or len(ids) > 200:
                continue
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    a, b = ids[i], ids[j]
                    pair = (min(a, b), max(a, b))
                    if pair in compared:
                        continue
                    compared.add(pair)
                    if (hashes[a] ^ hashes[b]).bit_count() <= near_dup_hamming:
                        uf.union(a, b)

    return {iid: uf.find(iid) for iid in uf.parent}


def _split_sizes(n: int, train_ratio: float, val_ratio: float) -> tuple[int, int, int]:
    """Jumlah kelompok untuk train/validation/test; pastikan semua split terisi."""
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    if n >= 3:
        n_train = min(max(n_train, 1), n - 2)
        n_val = min(max(n_val, 1), n - n_train - 1)
    else:
        n_train = min(max(n_train, 0), n)
        n_val = min(max(n_val, 0), n - n_train)
    return n_train, n_val, n - n_train - n_val


def _dominant_class(rows: list[dict[str, object]]) -> str:
    """Kelas paling sering pada satu kelompok (untuk split stratified)."""
    counts: Counter[str] = Counter()
    for r in rows:
        cls = r.get("class_id")
        if cls in CLASSES:
            counts[str(cls)] += 1
    if not counts:
        return "UNK"
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def group_aware_split(
    rows: list[dict[str, object]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    image_paths: dict[str, str] | None = None,
    groups: dict[str, str] | None = None,
    near_dup_hamming: int = 0,
) -> dict[str, str]:
    """Split per kelompok gambar (bukan per patch) supaya tidak ada leakage.

    Kelompok = image_id + hash isi file (exact-duplicate) + dHash (near-
    duplicate, opsional). Tiap kelompok utuh masuk ke satu split. Pembagian
    dilakukan stratified per kelas dominan kelompok agar 4 kelas tetap hadir
    di semua split.
    """
    if groups is None:
        groups = compute_groups(rows, image_paths=image_paths, near_dup_hamming=near_dup_hamming)

    # Kelompok -> image_id, dan kelas dominan tiap kelompok.
    members: dict[str, set[str]] = defaultdict(set)
    for iid, gid in groups.items():
        members[gid].add(iid)
    rows_by_group: dict[str, list[dict[str, object]]] = defaultdict(list)
    for r in rows:
        gid = groups.get(str(r["image_id"]))
        if gid is not None:
            rows_by_group[gid].append(r)

    buckets: dict[str, list[str]] = defaultdict(list)
    for gid in sorted(members):
        buckets[_dominant_class(rows_by_group.get(gid, []))].append(gid)

    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    for cls in sorted(buckets):
        gids = buckets[cls]
        rng.shuffle(gids)
        n_train, n_val, _ = _split_sizes(len(gids), train_ratio, val_ratio)
        for i, gid in enumerate(gids):
            if i < n_train:
                target = "train"
            elif i < n_train + n_val:
                target = "validation"
            else:
                target = "test"
            for iid in members[gid]:
                assignment[iid] = target
    return assignment


def assert_no_leakage(assignment: dict[str, str]) -> None:
    """Pastikan satu image_id hanya muncul di satu split (syarat T08)."""
    seen: dict[str, str] = {}
    for iid, split in assignment.items():
        if iid in seen and seen[iid] != split:
            raise AssertionError(f"leakage: {iid} ada di {seen[iid]} dan {split}")
        seen[iid] = split


def assert_no_group_leakage(groups: dict[str, str], assignment: dict[str, str]) -> None:
    """Pastikan seluruh anggota satu kelompok berada pada split yang sama."""
    by_group: dict[str, set[str]] = defaultdict(set)
    for iid, split in assignment.items():
        by_group[groups[iid]].add(split)
    leaking = {gid: splits for gid, splits in by_group.items() if len(splits) > 1}
    if leaking:
        raise AssertionError(f"leakage kelompok: {list(leaking.items())[:3]}")


def split_counts(assignment: dict[str, str]) -> dict[str, int]:
    """Hitung jumlah image_id per split."""
    counts = {"train": 0, "validation": 0, "test": 0}
    for split in assignment.values():
        counts[split] = counts.get(split, 0) + 1
    return counts


def group_size_stats(groups: dict[str, str]) -> dict[str, object]:
    """Ringkasan ukuran kelompok (untuk log: berapa grup, terbesar berapa)."""
    sizes: Counter[str] = Counter(groups.values())
    return {
        "n_groups": len(sizes),
        "n_images": len(groups),
        "largest": max(sizes.values()) if sizes else 0,
        "merged_images": sum(v - 1 for v in sizes.values()),
    }
