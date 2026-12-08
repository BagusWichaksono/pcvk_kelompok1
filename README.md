# Road Damage Classification (SVM) — Kelompok 1

Klasifikasi jenis kerusakan jalan (RDD2020: D00, D10, D20, D40) menggunakan
fitur HOG + klasifier SVM.

## Fase A — Fondasi Proyek (selesai)
- Struktur folder & konfigurasi proyek (`pyproject.toml`, `configs/base.yaml`).

## Fase B — Dataset, anotasi, dan pembentukan patch (selesai)
| Tugas | Hasil |
|---|---|
| T03 Dataset mentah RDD2020 | `archive/raw/rdd2020/` (train, test1, test2 × Czech/India/Japan) |
| T04 Inventaris dataset | `archive/manifests/inventory.csv`, `notebooks/01_dataset_exploration.ipynb` |
| T05 Parser XML PASCAL VOC | `ml/annotations.py` (filter label per objek) |
| T06 Validasi gambar/label/bbox | `archive/manifests/rejected_samples.csv` |
| T07 Manifest anotasi | `archive/manifests/annotations.csv` + `reports/figures/` |
| T08 Split group-aware | `archive/manifests/splits.csv` (`image_id`, `group_id`, `split`) |
| T09 Crop patch bbox | `archive/processed/patches/<split>/<class>/` + `patches.csv` |
| T10 Quality control patch | `ml/qc.py`, `notebooks/02_annotation_and_cropping.ipynb` |
| T11 Dokumentasi & test | `docs/DATA_DICTIONARY.md`, `tests/` |

## Cara menjalankan pipeline dataset
```bash
python -m ml.prepare_dataset --stage manifest  # T04/T06/T07: inventaris + manifest
python -m ml.prepare_dataset --stage split     # T08: kelompok + split 70/15/15
python -m ml.prepare_dataset --stage patch     # T09: crop + resize + augmentasi train
python -m ml.prepare_dataset                   # semua tahap
python -m ml.qc                                # T10: quality control patch
python -m pytest tests -q                      # T11: test pipeline dataset
```

## Struktur
```
configs/    konfigurasi eksperimen (YAML)
ml/         package inti pipeline (anotasi, dataset, crop, QC, model, evaluasi)
app/        antarmuka demo (Streamlit)
notebooks/  eksplorasi dataset & QC cropping
tests/      unit test
docs/       dokumentasi & data dictionary
archive/    data mentah, patch hasil crop, fitur, manifest
artifacts/  model terlatih, metrik, metadata
reports/    figure, tabel hasil, draft laporan akhir
```

## Detail data
Lihat `docs/DATA_DICTIONARY.md` untuk struktur dataset, arti kolom CSV,
aturan validasi, dan cara split anti-leakage.
