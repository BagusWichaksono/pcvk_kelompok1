# Road Damage Classification — Rencana & Dokumentasi

## Fase A — Fondasi Proyek (selesai)
Tujuan: menyiapkan kerangka repo agar tiap anggota punya titik kerja yang sama.

Cakupan fase A:
- Struktur folder proyek.
- File kerangka berisi docstring/komen singkat (belum ada implementasi).
- Konfigurasi: `pyproject.toml`, `configs/base.yaml`, `.gitignore`.

## Pembagian per anggota
| Anggota | Fokus |
|---|---|
| Anggota 1 | Dataset & preprocessing (`ml/dataset.py`) |
| Anggota 2 | Ekstraksi fitur & model SVM (`ml/features.py`, `ml/train.py`) |
| Anggota 3 | Evaluasi, visualisasi, demo app (`ml/evaluate.py`, `app/`) |

## Label kelas (RDD2020)
| Kode | Jenis kerusakan |
|---|---|
| D00 | Retak memanjang (longitudinal crack) |
| D10 | Retak melintang (transverse crack) |
| D20 | Retak buaya (alligator crack) |
| D40 | Lubang (pothole) |

## Fase selanjutnya
Diisi setelah fase A disepakati.
