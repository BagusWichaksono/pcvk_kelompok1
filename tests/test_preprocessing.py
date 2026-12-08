"""Test untuk ml/preprocessing.py & ml/qc.py: crop, resize, augmentasi, QC."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml.preprocessing import (
    PATCH_FIELDS,
    crop_bbox,
    load_image,
    make_augmentations,
    patch_filename,
    resize_patch,
    save_patch,
)
from ml.qc import check_patch


def _textured_image(h: int = 200, w: int = 200) -> np.ndarray:
    """Citra BGR sintetis dengan tekstur (agar tidak dianggap 'seragam')."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)


def test_crop_bbox_applies_padding_and_clips() -> None:
    """Crop harus menerapkan padding lalu clip ke batas citra."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    patch = crop_bbox(img, (10, 10, 50, 50), padding=0.10)
    # bbox 40x40 + padding 4 px tiap sisi -> 48x48
    assert patch.shape[:2] == (48, 48)


def test_crop_bbox_clips_at_image_edge() -> None:
    """bbox di pojok kanan bawah tidak boleh melebihi ukuran citra."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    patch = crop_bbox(img, (80, 80, 100, 100), padding=0.5)
    assert patch.shape[0] <= 100 and patch.shape[1] <= 100


def test_crop_bbox_rejects_invalid_bbox() -> None:
    """bbox terbalik harus melempar ValueError."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        crop_bbox(img, (60, 60, 40, 40))


def test_resize_patch_returns_square() -> None:
    """Semua patch harus menjadi persegi patch_size x patch_size."""
    patch = _textured_image(37, 91)
    out = resize_patch(patch, 128)
    assert out.shape[:2] == (128, 128)


def test_make_augmentations_keeps_shape() -> None:
    """Augmentasi flip & rot90 tidak mengubah bentuk patch persegi."""
    patch = _textured_image(128, 128)
    augs = make_augmentations(patch)
    assert set(augs) == {"flip_h", "rot90"}
    assert all(a.shape == patch.shape for a in augs.values())
    assert np.array_equal(augs["flip_h"], patch[:, ::-1])


def test_save_and_load_patch_roundtrip(tmp_path: Path) -> None:
    """Patch yang disimpan bisa dibaca kembali dengan ukuran sama."""
    patch = _textured_image(64, 64)
    out = save_patch(patch, tmp_path / "sub" / "p.jpg")
    back = load_image(out)
    assert back.shape[:2] == (64, 64)


def test_load_image_raises_for_missing_file(tmp_path: Path) -> None:
    """File tidak ada -> FileNotFoundError (bukan None diam-diam)."""
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "tidak_ada.jpg")


def test_patch_filename_is_unique_and_safe() -> None:
    """Nama patch memuat negara+stem, tanpa separator path, dan unik per objek."""
    a = patch_filename("Czech/Czech_000021", 0)
    b = patch_filename("Czech/Czech_000021", 1)
    c = patch_filename("India/Czech_000021", 0)
    assert a == "Czech_000021_Czech_00.jpg"
    assert a != b and a != c
    assert "/" not in a and "\\" not in a


def test_patch_fields_contains_required_columns() -> None:
    """Metadata patch wajib memuat label, sumber gambar, dan flag augmentasi."""
    for col in ("patch_path", "split", "class_id", "source_image_id", "is_augmented"):
        assert col in PATCH_FIELDS


def test_qc_accepts_textured_patch() -> None:
    """Patch bertekstur wajar harus lolos QC."""
    assert check_patch(_textured_image(128, 128)) == []


def test_qc_flags_uniform_patch() -> None:
    """Patch hampir seragam (crop kosong/latar) harus ditandai."""
    flat = np.full((128, 128, 3), 128, dtype=np.uint8)
    reasons = check_patch(flat)
    assert any("nyaris seragam" in r for r in reasons)


def test_qc_flags_too_dark_and_too_small() -> None:
    """Patch terlalu gelap dan terlalu kecil harus ditandai."""
    dark = np.zeros((16, 16, 3), dtype=np.uint8)
    reasons = check_patch(dark)
    assert any("terlalu kecil" in r for r in reasons)
    assert any("terlalu gelap" in r for r in reasons)


def test_resize_patch_preserves_aspect_ratio_without_black_bars() -> None:
    """Letterbox: rasio aspek dijaga, sisa ruang diisi replikasi tepi (bukan hitam)."""
    patch = np.full((20, 60, 3), 200, dtype=np.uint8)
    out = resize_patch(patch, 128)

    assert out.shape == (128, 128, 3)
    # Citra 3:1 di-resize -> tinggi kecil, padding atas/bawah; tepi ikut warna asli.
    assert out.min() >= 190
    assert np.array_equal(out[0, :], out[64, :])
