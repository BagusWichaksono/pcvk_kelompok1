# Road Damage Classification (SVM) — Kelompok 1

Klasifikasi jenis kerusakan jalan (RDD2020: D00, D10, D20, D40) menggunakan
fitur HOG + klasifier SVM. Repo ini adalah *scaffold* proyek; isi kode diisi
bertahap per fase.

## Fase A — Fondasi Proyek (scaffold)
- Struktur folder & file kerangka (belum ada implementasi).
- Konfigurasi proyek: `pyproject.toml`, `configs/base.yaml`, `.gitignore`.

## Struktur
```
configs/    konfigurasi eksperimen (YAML)
ml/         package inti pipeline (data, fitur, model, evaluasi, utils)
app/        antarmuka demo (Streamlit)
notebooks/  eksplorasi & laporan analisis
tests/      unit test
docs/       dokumentasi & catatan rapat
archive/    data mentah, patch hasil crop, fitur, manifest
artifacts/  model terlatih, metrik, metadata
reports/    figure, tabel hasil, draft laporan akhir
```

## Status
Fase A selesai: kerangka proyek. Tahap berikutnya diisi pada fase selanjutnya.
