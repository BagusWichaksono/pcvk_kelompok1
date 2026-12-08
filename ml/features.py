"""Ekstraksi fitur citra (Fase C): statistik warna RGB, GLCM, dan LTP.

API utama:
    vector, names = extract_features(image_bgr, config)

`image_bgr` adalah numpy array BGR uint8 (hasil `cv2.imread`) atau grayscale.
Semua nama fitur deterministik dan urutannya tidak berubah antar pemanggilan,
sehingga training dan API memakai vektor yang sama.
"""

from __future__ import annotations

import numpy as np

from ml.preprocessing import ensure_bgr_uint8, to_grayscale

COLOR_STATS = ("mean", "std", "skewness", "kurtosis", "entropy", "range")
GLCM_PROPS = ("asm", "contrast", "correlation", "entropy")

# Cache LUT uniform LTP (256 kode -> 59 bin).
_LTP_LUT: dict[int, np.ndarray] = {}


def _features_config(config: dict) -> dict:
    """Ambil blok `features` dari config penuh (atau config itu sendiri)."""
    return config.get("features", config)


def _sanitize(vector: np.ndarray) -> np.ndarray:
    """Ganti NaN/inf dengan 0 agar fitur selalu finite (T14/T15)."""
    vector = np.asarray(vector, dtype=np.float64)
    return np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# T14: statistik warna RGB (18 fitur = 3 kanal x 6 statistik)
# ---------------------------------------------------------------------------


def extract_color_features(image: np.ndarray, config: dict | None = None) -> np.ndarray:
    """Hitung 6 statistik untuk tiap kanal R, G, B (total 18 fitur).

    Statistik: mean, std (populasi), skewness, kurtosis (excess), entropy
    (histogram 256 bin, basis 2), dan range (max-min). Input BGR dikonversi
    ke RGB terlebih dahulu; urutan kanal pada nama fitur adalah R, G, B.
    """
    cfg = (_features_config(config) if config else {}).get("color", {})
    bins = int(cfg.get("entropy_bins", 256))

    image = ensure_bgr_uint8(image)
    rgb = image[:, :, ::-1]  # BGR -> RGB
    feats: list[float] = []
    for channel in range(3):
        values = rgb[:, :, channel].astype(np.float64).ravel()
        mean = float(values.mean())
        std = float(values.std())
        if std > 0:
            centered = values - mean
            skew = float(np.mean(centered**3) / std**3)
            kurt = float(np.mean(centered**4) / std**4 - 3.0)
        else:
            skew = 0.0
            kurt = 0.0

        counts = np.bincount(rgb[:, :, channel].ravel(), minlength=bins)[:bins]
        probabilities = counts[counts > 0] / values.size
        entropy = float(-np.sum(probabilities * np.log2(probabilities)))

        feats.extend([mean, std, skew, kurt, entropy, float(values.max() - values.min())])
    return _sanitize(np.array(feats))


def color_feature_names(config: dict | None = None) -> list[str]:
    """Nama 18 fitur warna dengan urutan tetap (R, G, B x 6 statistik)."""
    return [f"color_{ch}_{stat}" for ch in ("R", "G", "B") for stat in COLOR_STATS]


# ---------------------------------------------------------------------------
# T15: GLCM (16 fitur = 4 arah x 4 properti)
# ---------------------------------------------------------------------------


def _glcm_matrix(
    quantized: np.ndarray, levels: int, dy: int, dx: int, symmetric: bool
) -> np.ndarray:
    """Matriks GLCM ternormalisasi untuk pergeseran (dy, dx)."""
    h, w = quantized.shape
    if dy >= 0:
        ay, by = slice(0, h - dy), slice(dy, h)
    else:
        ay, by = slice(-dy, h), slice(0, h + dy)
    if dx >= 0:
        ax, bx = slice(0, w - dx), slice(dx, w)
    else:
        ax, bx = slice(-dx, w), slice(0, w + dx)

    a = quantized[ay, ax].astype(np.int64).ravel()
    b = quantized[by, bx].astype(np.int64).ravel()
    matrix = np.bincount(a * levels + b, minlength=levels * levels).reshape(levels, levels)
    matrix = matrix.astype(np.float64)
    if symmetric:
        matrix = matrix + matrix.T
    total = matrix.sum()
    if total > 0:
        matrix /= total
    return matrix


def _glcm_properties(matrix: np.ndarray) -> list[float]:
    """ASM, contrast, correlation, dan entropy dari satu matriks GLCM."""
    levels = matrix.shape[0]
    idx = np.arange(levels, dtype=np.float64)
    p = matrix

    asm = float(np.sum(p**2))

    i, j = np.meshgrid(idx, idx, indexing="ij")
    contrast = float(np.sum(p * (i - j) ** 2))

    px = p.sum(axis=1)
    py = p.sum(axis=0)
    mean_x = float(np.sum(idx * px))
    mean_y = float(np.sum(idx * py))
    std_x = float(np.sqrt(np.sum(px * (idx - mean_x) ** 2)))
    std_y = float(np.sqrt(np.sum(py * (idx - mean_y) ** 2)))
    if std_x > 0 and std_y > 0:
        correlation = float(
            np.sum((i - mean_x) * (j - mean_y) * p) / (std_x * std_y)
        )
    else:
        correlation = 0.0

    positive = p[p > 0]
    entropy = float(-np.sum(positive * np.log2(positive)))

    return [asm, contrast, correlation, entropy]


def extract_glcm_features(image: np.ndarray, config: dict | None = None) -> np.ndarray:
    """Hitung GLCM 4 arah x 4 properti (16 fitur).

    Citra diubah ke grayscale lalu dikuantisasi ke `levels` (default 16).
    Arah: 0, 45, 90, 135 derajat dengan jarak `distance` (default 1).
    """
    cfg = (_features_config(config) if config else {}).get("glcm", {})
    levels = int(cfg.get("levels", 16))
    distance = int(cfg.get("distance", 1))
    angles = list(cfg.get("angles", [0, 45, 90, 135]))
    symmetric = bool(cfg.get("symmetric", True))

    gray = to_grayscale(image)
    quantized = np.clip((gray.astype(np.int32) * levels) // 256, 0, levels - 1).astype(np.uint8)

    offsets = {
        0: (0, distance),
        45: (-distance, distance),
        90: (-distance, 0),
        135: (-distance, -distance),
    }
    feats: list[float] = []
    for angle in angles:
        dy, dx = offsets[int(angle)]
        feats.extend(_glcm_properties(_glcm_matrix(quantized, levels, dy, dx, symmetric)))
    return _sanitize(np.array(feats))


def glcm_feature_names(config: dict | None = None) -> list[str]:
    """Nama 16 fitur GLCM dengan urutan tetap (arah lalu properti)."""
    cfg = (_features_config(config) if config else {}).get("glcm", {})
    angles = list(cfg.get("angles", [0, 45, 90, 135]))
    return [f"glcm_{int(a)}_{prop}" for a in angles for prop in GLCM_PROPS]


# ---------------------------------------------------------------------------
# T16: Local Ternary Pattern (uniform, 118 fitur = 59 upper + 59 lower)
# ---------------------------------------------------------------------------


def _uniform_lut(neighbors: int = 8) -> np.ndarray:
    """Tabel 256 kode biner -> indeks bin uniform (<= 2 transisi bit)."""
    if neighbors in _LTP_LUT:
        return _LTP_LUT[neighbors]

    n_codes = 1 << neighbors
    uniform_codes = []
    for code in range(n_codes):
        bits = [(code >> k) & 1 for k in range(neighbors)]
        transitions = sum(bits[k] != bits[(k + 1) % neighbors] for k in range(neighbors))
        if transitions <= 2:
            uniform_codes.append(code)
    uniform_codes.sort()
    mapping = {code: idx for idx, code in enumerate(uniform_codes)}
    lut = np.array(
        [mapping.get(code, len(uniform_codes)) for code in range(n_codes)], dtype=np.int32
    )
    _LTP_LUT[neighbors] = lut
    return lut


def extract_ltp_features(image: np.ndarray, config: dict | None = None) -> np.ndarray:
    """Hitung histogram upper/lower LTP (2 x 59 = 118 fitur).

    Untuk tiap piksel dibandingkan 8 tetangga pada `radius` tertentu dengan
    ambang `threshold`: bit 1 pada pola upper bila tetangga > pusat + threshold,
    bit 1 pada pola lower bila tetangga < pusat - threshold. Kode biner dipetakan
    ke pola uniform (<= 2 transisi), lalu histogram dinormalisasi L1.
    """
    cfg = (_features_config(config) if config else {}).get("ltp", {})
    radius = int(cfg.get("radius", 1))
    neighbors = int(cfg.get("neighbors", 8))
    threshold = int(cfg.get("threshold", 5))
    if neighbors != 8:
        raise ValueError("implementasi LTP saat ini hanya mendukung 8 tetangga")

    lut = _uniform_lut(neighbors)
    n_bins = int(lut.max()) + 1

    gray = to_grayscale(image).astype(np.int16)
    h, w = gray.shape
    if h <= 2 * radius or w <= 2 * radius:
        raise ValueError(f"citra terlalu kecil untuk LTP radius {radius}: {w}x{h}")

    padded = np.pad(gray, radius, mode="reflect")
    center = padded[radius : radius + h, radius : radius + w]

    offsets = [
        (-radius, -radius),
        (-radius, 0),
        (-radius, radius),
        (0, radius),
        (radius, radius),
        (radius, 0),
        (radius, -radius),
        (0, -radius),
    ]
    upper_code = np.zeros((h, w), dtype=np.uint16)
    lower_code = np.zeros((h, w), dtype=np.uint16)
    for k, (dy, dx) in enumerate(offsets):
        neighbor = padded[radius + dy : radius + dy + h, radius + dx : radius + dx + w]
        upper_code |= ((neighbor > center + threshold).astype(np.uint16) << k)
        lower_code |= ((neighbor < center - threshold).astype(np.uint16) << k)

    upper_hist = np.bincount(lut[upper_code.ravel()], minlength=n_bins).astype(np.float64)
    lower_hist = np.bincount(lut[lower_code.ravel()], minlength=n_bins).astype(np.float64)
    upper_hist /= upper_hist.sum() or 1.0
    lower_hist /= lower_hist.sum() or 1.0

    return _sanitize(np.concatenate([upper_hist, lower_hist]))


def ltp_feature_names(config: dict | None = None) -> list[str]:
    """Nama 118 fitur LTP (upper 59, lower 59)."""
    cfg = (_features_config(config) if config else {}).get("ltp", {})
    bins = int(cfg.get("bins", 59))
    return [f"ltp_upper_{i}" for i in range(bins)] + [f"ltp_lower_{i}" for i in range(bins)]


# ---------------------------------------------------------------------------
# T17: penggabungan descriptor
# ---------------------------------------------------------------------------

_EXTRACTORS = {
    "color": extract_color_features,
    "glcm": extract_glcm_features,
    "ltp": extract_ltp_features,
}

_NAMERS = {
    "color": color_feature_names,
    "glcm": glcm_feature_names,
    "ltp": ltp_feature_names,
}

DEFAULT_DESCRIPTORS = ("color", "glcm", "ltp")


def feature_names(config: dict | None = None, descriptors: tuple[str, ...] | None = None) -> list[str]:
    """Daftar nama fitur sesuai descriptor terpilih, urutan selalu sama."""
    chosen = tuple(descriptors or DEFAULT_DESCRIPTORS)
    names: list[str] = []
    for descriptor in chosen:
        if descriptor not in _NAMERS:
            raise ValueError(f"descriptor tidak dikenal: {descriptor}")
        names.extend(_NAMERS[descriptor](config))
    return names


def extract_features(
    image: np.ndarray,
    config: dict | None = None,
    descriptors: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Ekstrak vektor fitur final + nama fitur untuk satu citra.

    `descriptors` memilih subset (mis. `("color", "glcm")`); default semuanya.
    Input adalah citra BGR uint8 (atau grayscale). Label kelas TIDAK pernah
    dimasukkan ke vektor fitur.
    """
    chosen = tuple(descriptors or DEFAULT_DESCRIPTORS)
    image = ensure_bgr_uint8(image)
    vectors = []
    for descriptor in chosen:
        if descriptor not in _EXTRACTORS:
            raise ValueError(f"descriptor tidak dikenal: {descriptor}")
        vectors.append(_EXTRACTORS[descriptor](image, config))
    vector = _sanitize(np.concatenate(vectors)) if vectors else np.zeros(0)
    names = feature_names(config, chosen)
    if len(vector) != len(names):
        raise AssertionError(
            f"jumlah fitur ({len(vector)}) != jumlah nama ({len(names)})"
        )
    return vector, names


def extract_all_features(
    image: np.ndarray,
    config: dict | None = None,
    descriptors: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Alias eksplisit untuk `extract_features` (T17)."""
    return extract_features(image, config, descriptors)
