"""Fungsi bantu umum: load config YAML, set seed, logging, path helper."""

from __future__ import annotations

import csv
import logging
import random
from pathlib import Path
from typing import Any, Iterable, Sequence

# Root repo = dua level di atas file ini (ml/utils.py -> repo root).
REPO_ROOT = Path(__file__).resolve().parents[1]


def get_logger(name: str = "ml") -> logging.Logger:
    """Ambil logger dengan format ringkas; tidak menambah handler ganda."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def resolve_path(path: str | Path) -> Path:
    """Ubah path relatif (dari config) menjadi absolut terhadap root repo."""
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p)


def load_config(path: str | Path = "configs/base.yaml") -> dict[str, Any]:
    """Baca konfigurasi YAML dari path (relatif ke root repo)."""
    import yaml  # import lokal agar modul ini tetap bisa diimpor tanpa pyyaml

    with resolve_path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Set seed global supaya hasil eksperimen reproducible."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy selalu ada di env proyek
        pass


def ensure_dir(path: str | Path) -> Path:
    """Buat folder (beserta parent-nya) jika belum ada, lalu kembalikan path-nya."""
    p = resolve_path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_csv(path: str | Path, rows: Iterable[dict[str, Any]], fields: Sequence[str]) -> Path:
    """Tulis list of dict ke CSV dengan header `fields` (urutan kolom terjaga)."""
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return p


def read_csv(path: str | Path) -> list[dict[str, str]]:
    """Baca CSV menjadi list of dict (semua nilai string)."""
    p = resolve_path(path)
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def rel_to_root(path: str | Path) -> str:
    """Representasi path relatif terhadap root repo (pakai '/' agar portabel).

    Jika path berada di luar root repo (mis. folder temp saat test), kembalikan
    path absolutnya apa adanya.
    """
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()
