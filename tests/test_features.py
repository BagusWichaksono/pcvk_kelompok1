"""Test fitur Fase C: warna RGB, GLCM, LTP, dan API gabungan (T18)."""

from __future__ import annotations

import numpy as np
import pytest

from ml.features import (
    color_feature_names,
    extract_all_features,
    extract_color_features,
    extract_features,
    extract_glcm_features,
    extract_ltp_features,
    feature_names,
    glcm_feature_names,
    ltp_feature_names,
)
from ml.preprocessing import ensure_bgr_uint8, to_grayscale


def _textured_bgr(h: int = 128, w: int = 128, seed: int = 0) -> np.ndarray:
    """Patch BGR sintetis bertekstur (noise) yang deterministik."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def _striped_bgr(h: int = 128, w: int = 128) -> np.ndarray:
    """Patch dengan pola garis (tekstur terarah, bukan noise)."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, ::2] = 200
    img[:, 1::2] = 40
    return img


CONFIG = {
    "features": {
        "color": {"entropy_bins": 256},
        "glcm": {"levels": 16, "distance": 1, "angles": [0, 45, 90, 135]},
        "ltp": {"radius": 1, "neighbors": 8, "threshold": 5, "bins": 59},
    }
}


def test_color_features_dimension_and_names() -> None:
    """18 fitur warna dengan nama R,G,B x 6 statistik."""
    vector = extract_color_features(_textured_bgr(), CONFIG)
    assert vector.shape == (18,)
    assert len(color_feature_names()) == 18
    assert color_feature_names()[:6] == [
        "color_R_mean",
        "color_R_std",
        "color_R_skewness",
        "color_R_kurtosis",
        "color_R_entropy",
        "color_R_range",
    ]


def test_color_features_use_rgb_channel_order() -> None:
    """Input BGR (10,20,30) -> R=30, G=20, B=10 pada urutan nama RGB."""
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[:, :] = (10, 20, 30)  # B, G, R
    vector = extract_color_features(image, CONFIG)
    means = vector[[0, 6, 12]]  # mean R, G, B
    assert means.tolist() == [30.0, 20.0, 10.0]


def test_glcm_features_dimension() -> None:
    """16 fitur GLCM (4 arah x 4 properti)."""
    vector = extract_glcm_features(_textured_bgr(), CONFIG)
    assert vector.shape == (16,)
    assert len(glcm_feature_names(CONFIG)) == 16
    assert glcm_feature_names(CONFIG)[0] == "glcm_0_asm"


def test_ltp_features_dimension() -> None:
    """118 fitur LTP (59 upper + 59 lower)."""
    vector = extract_ltp_features(_textured_bgr(), CONFIG)
    assert vector.shape == (118,)
    assert len(ltp_feature_names(CONFIG)) == 118
    assert np.isclose(vector.sum(), 2.0)  # dua histogram, masing-masing L1 = 1


def test_ltp_constant_image_is_uniform_zero() -> None:
    """Citra konstan -> semua kode 0, kedua histogram menumpuk di bin 0."""
    image = np.full((64, 64, 3), 120, dtype=np.uint8)
    vector = extract_ltp_features(image, CONFIG)
    assert vector[0] == pytest.approx(1.0)
    assert vector[59] == pytest.approx(1.0)
    assert vector.sum() == pytest.approx(2.0)


def test_all_features_finite_for_constant_and_noise() -> None:
    """Tidak boleh ada NaN/inf, baik citra konstan maupun noise."""
    for image in (np.full((128, 128, 3), 7, dtype=np.uint8), _textured_bgr()):
        vector = extract_color_features(image, CONFIG)
        assert np.isfinite(vector).all()

        vector = extract_glcm_features(image, CONFIG)
        assert np.isfinite(vector).all()

        vector = extract_ltp_features(image, CONFIG)
        assert np.isfinite(vector).all()


def test_glcm_constant_image_has_zero_correlation_and_entropy() -> None:
    """GLCM citra konstan: correlation 0 (std=0) dan entropy 0."""
    image = np.full((32, 32, 3), 90, dtype=np.uint8)
    vector = extract_glcm_features(image, CONFIG)
    # urutan per arah: asm, contrast, correlation, entropy
    assert vector[1] == pytest.approx(0.0)
    assert vector[2] == pytest.approx(0.0)
    assert vector[3] == pytest.approx(0.0)


def test_extract_features_dimension_matches_names() -> None:
    """Total 152 fitur = 18 warna + 16 GLCM + 118 LTP, cocok dengan nama."""
    vector, names = extract_features(_textured_bgr(), CONFIG)
    assert vector.shape == (152,)
    assert len(names) == 152
    assert names == feature_names(CONFIG)


def test_extract_features_subset_descriptors() -> None:
    """Subset descriptor menghasilkan dimensi dan nama yang konsisten."""
    vector, names = extract_all_features(_textured_bgr(), CONFIG, descriptors=("color", "glcm"))
    assert vector.shape == (34,)
    assert names[:18] == color_feature_names()
    assert names[18:] == glcm_feature_names(CONFIG)


def test_features_are_deterministic() -> None:
    """Input identik -> vektor identik (byte-per-byte)."""
    image = _striped_bgr()
    first, _ = extract_features(image, CONFIG)
    second, _ = extract_features(image.copy(), CONFIG)
    assert np.array_equal(first, second)


def test_grayscale_input_is_accepted() -> None:
    """Citra grayscale 2D diterima dan diperlakukan sebagai 3 kanal sama."""
    gray = np.full((32, 32), 100, dtype=np.uint8)
    vector, _ = extract_features(gray, CONFIG)
    assert vector.shape == (152,)


def test_invalid_image_raises() -> None:
    """Array kosong atau kanal tidak didukung harus error terkontrol."""
    with pytest.raises(ValueError):
        ensure_bgr_uint8(np.zeros((0, 0, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        ensure_bgr_uint8(np.zeros((10, 10, 4), dtype=np.uint8))
    with pytest.raises(TypeError):
        ensure_bgr_uint8("bukan gambar")  # type: ignore[arg-type]


def test_to_grayscale_returns_2d() -> None:
    """Konversi grayscale selalu menghasilkan array 2D."""
    assert to_grayscale(_textured_bgr()).ndim == 2
