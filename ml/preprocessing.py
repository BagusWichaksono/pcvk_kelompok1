"""Crop patch dari bounding box berlabel (T09) + augmentasi ringan."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ml.utils import get_logger

logger = get_logger("ml.preprocessing")

# Header CSV metadata patch hasil crop.
PATCH_FIELDS = [
    "patch_path",
    "split",
    "class_id",
    "country",
    "source_image_id",
    "object_index",
    "bbox_xmin",
    "bbox_ymin",
    "bbox_xmax",
    "bbox_ymax",
    "patch_width",
    "patch_height",
    "is_augmented",
]

# Tambahan margin di sekitar bbox (fraksi sisi bbox) supaya konteks jalan ikut.
DEFAULT_PADDING = 0.10


def load_image(path: str | Path) -> np.ndarray:
    """Baca citra BGR dengan OpenCV; raise jika gagal dibuka."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"gagal membaca citra: {path}")
    return img


def ensure_bgr_uint8(image: np.ndarray) -> np.ndarray:
    """Validasi & normalisasi citra menjadi BGR uint8 3-kanal.

    Menerima citra berwarna (BGR) atau grayscale (2D, akan dijadikan 3 kanal).
    Menolak citra kosong, bukan array, atau jumlah kanal tidak didukung.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("citra harus berupa numpy array")
    if image.size == 0 or image.ndim not in (2, 3):
        raise ValueError(f"citra tidak valid: shape={getattr(image, 'shape', None)}")
    if image.ndim == 3 and image.shape[2] not in (1, 3):
        raise ValueError(f"jumlah kanal tidak didukung: {image.shape[2]}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Ubah citra BGR/grayscale menjadi grayscale uint8 (2D)."""
    img = ensure_bgr_uint8(image)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def crop_bbox(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    padding: float = DEFAULT_PADDING,
) -> np.ndarray:
    """Crop bbox dengan margin `padding`, lalu clip ke batas citra.

    Ukuran hasil belum di-resize; lihat `resize_patch`.
    """
    h, w = image.shape[:2]
    xmin, ymin, xmax, ymax = bbox
    pad_x = int(round((xmax - xmin) * padding))
    pad_y = int(round((ymax - ymin) * padding))
    x1 = max(0, xmin - pad_x)
    y1 = max(0, ymin - pad_y)
    x2 = min(w, xmax + pad_x)
    y2 = min(h, ymax + pad_y)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"bbox tidak valid setelah clipping: {(x1, y1, x2, y2)}")
    return image[y1:y2, x1:x2].copy()


def resize_patch(patch: np.ndarray, size: int) -> np.ndarray:
    """Ubah patch menjadi `size x size` TANPA merusak rasio aspek (letterbox).

    Sisi terpanjang diskalakan ke `size`, lalu sisa ruang diisi dengan
    mereplikasi piksel tepi (`BORDER_REPLICATE`). Replikasi dipilih agar tidak
    memunculkan garis hitam yang bisa mengacaukan fitur warna/GLCM pada Fase C.
    """
    h, w = patch.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("patch kosong")
    scale = min(size / w, size / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(patch, (new_w, new_h), interpolation=interpolation)

    top = (size - new_h) // 2
    bottom = size - new_h - top
    left = (size - new_w) // 2
    right = size - new_w - left
    if top or bottom or left or right:
        resized = cv2.copyMakeBorder(
            resized, top, bottom, left, right, borderType=cv2.BORDER_REPLICATE
        )
    return resized


def make_augmentations(patch: np.ndarray) -> dict[str, np.ndarray]:
    """Augmentasi ringan untuk patch training: flip horizontal & rotasi 90 derajat.

    Kunci dict dipakai sebagai suffix nama file. Patch validasi/test tidak
    diaugmentasi agar evaluasi tetap bersih.
    """
    return {
        "flip_h": cv2.flip(patch, 1),
        "rot90": cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE),
    }


def patch_filename(image_id: str, object_index: int, suffix: str = "") -> str:
    """Nama file patch unik & aman filesystem: `<stem>_<country>_<obj>[_suffix].jpg`.

    `image_id` berbentuk `<country>/<stem>`; karena stem RDD2020 sudah memuat
    nama negara (Czech_000021), urutan dibalik agar tidak jadi
    `Czech_Czech_000021`. Separator path tetap diganti '_' agar aman.
    """
    country, _, stem = image_id.partition("/")
    base = f"{stem}_{country}" if country else image_id.replace("/", "_")
    tail = f"_{suffix}" if suffix else ""
    return f"{base}_{int(object_index):02d}{tail}.jpg"



def save_patch(patch: np.ndarray, out_path: str | Path) -> Path:
    """Simpan patch sebagai JPEG (kualitas 95) dan kembalikan path-nya."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), patch, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise IOError(f"gagal menyimpan patch: {out_path}")
    return out_path
