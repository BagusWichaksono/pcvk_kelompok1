"""Test untuk ml/utils.py (load config, seed, path helper, CSV I/O)."""

from __future__ import annotations

from pathlib import Path

from ml.utils import (
    REPO_ROOT,
    ensure_dir,
    load_config,
    read_csv,
    rel_to_root,
    resolve_path,
    set_seed,
    write_csv,
)


def test_load_config_reads_base_yaml() -> None:
    """configs/base.yaml harus terbaca dan memuat kunci penting."""
    cfg = load_config("configs/base.yaml")

    assert cfg["data"]["classes"] == ["D00", "D10", "D20", "D40"]
    assert cfg["preprocess"]["patch_size"] == 128
    assert cfg["features"]["method"] == "hog"
    assert cfg["model"]["type"] == "svc"


def test_resolve_path_relative_to_repo_root() -> None:
    """Path relatif diubah menjadi absolut terhadap root repo."""
    assert resolve_path("configs/base.yaml") == REPO_ROOT / "configs" / "base.yaml"
    absolute = REPO_ROOT / "configs" / "base.yaml"
    assert resolve_path(absolute) == absolute


def test_ensure_dir_creates_folder(tmp_path: Path) -> None:
    """ensure_dir membuat folder bertingkat."""
    target = ensure_dir(tmp_path / "a" / "b")
    assert target.is_dir()


def test_write_and_read_csv_roundtrip(tmp_path: Path) -> None:
    """CSV yang ditulis harus bisa dibaca kembali dengan kolom sama."""
    path = tmp_path / "out.csv"
    rows = [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]

    write_csv(path, rows, ["a", "b"])
    back = read_csv(path)

    assert [r["a"] for r in back] == ["1", "2"]
    assert [r["b"] for r in back] == ["x", "y"]


def test_set_seed_is_reproducible() -> None:
    """Seed yang sama menghasilkan urutan acak yang sama."""
    import random

    set_seed(123)
    first = [random.random() for _ in range(3)]
    set_seed(123)
    second = [random.random() for _ in range(3)]

    assert first == second


def test_rel_to_root_uses_forward_slashes() -> None:
    """Representasi path memakai '/' agar portabel lintas OS."""
    rel = rel_to_root(REPO_ROOT / "configs" / "base.yaml")
    assert rel == "configs/base.yaml"

