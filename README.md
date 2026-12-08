# Road Damage Classification (SVM) — Kelompok 1

Klasifikasi jenis kerusakan jalan (RDD2020: D00, D10, D20, D40) menggunakan
fitur statistik warna RGB + GLCM + LTP, dengan klasifier SVM (Linear/RBF).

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

## Fase C — Feature engineering dan eksperimen SVM (selesai)
| Tugas | Hasil |
|---|---|
| T12 Spesifikasi fitur | `docs/METHODOLOGY.md`, `configs/experiment.yaml` |
| T13 Preprocessing patch | `ml/preprocessing.py` (`ensure_bgr_uint8`, `resize_patch`) |
| T14 Statistik warna RGB | 18 fitur (`ml/features.py`) |
| T15 GLCM | 16 fitur (4 arah × 4 properti) |
| T16 LTP | 118 fitur (59 upper + 59 lower, uniform) |
| T17 API fitur | `extract_features(image, config)` → vektor 152 dim + nama |
| T18 Unit test fitur | `tests/test_features.py` |
| T19 Feature matrix | `archive/features/{train,validation,test}.npz` + `feature_schema.json` |
| T20 Skenario C1–C5 | `configs/experiment.yaml` |
| T21 Baseline SVM | Pipeline `StandardScaler + SVC`, `class_weight=balanced` |
| T22 Tuning | `StratifiedGroupKFold`, macro F1, hanya pada train |
| T23 Perbandingan kandidat | `reports/experiment_results/comparison.csv`, `summary.md` |
| T24 Evaluasi test | `artifacts/metrics/metrics.json`, `reports/figures/confusion_matrix.png` |
| T25 Model + metadata | `artifacts/models/road_damage_svm.joblib`, `artifacts/metadata/model_metadata.json` |

Hasil akhir (test, dievaluasi sekali): **accuracy 0,8107 · macro F1 0,8191**.
Model terpilih: C5 (Color+GLCM+LTP, 152 fitur) + SVM RBF (`C=10`, `gamma=scale`).
Rincian: `reports/experiment_results/interpretasi_final.md`.

## Fase D — API, antarmuka, dan integrasi (selesai)
| Tugas | Hasil |
|---|---|
| T26 Kontrak API | `docs/API_CONTRACT.md` |
| T27 Backend FastAPI | `app/main.py` (`/api/health`, `/api/metrics`, `/`, static) |
| T28 Endpoint prediksi | `POST /api/predict`, inferensi di `ml/predict.py` |
| T29 Struktur halaman | `app/static/index.html` |
| T30 Styling responsif | `app/static/styles.css` |
| T31 Integrasi frontend | `app/static/app.js` (upload, preview, hasil, metrik) |
| T32 Test backend & prediksi | `tests/test_api.py`, `tests/test_predict.py` |
| T33 Smoke test UI | `reports/experiment_results/smoke_test_ui.md`, `reports/figures/ui_hasil_prediksi.jpg` |
| T34 README final | dokumen ini, `docs/PROJECT_SCOPE.md`, seluruh `docs/` |
| T35 Uji penerimaan | `reports/experiment_results/acceptance_checklist.md` |

Aplikasi menjelaskan bahwa input adalah **satu crop/patch kerusakan**, bukan
pendeteksi lokasi otomatis pada foto jalan penuh. `decision_scores` dari SVM
ditampilkan sebagai skor keputusan, **bukan** probabilitas/confidence.

## Setup environment
```bash
uv sync --dev
uv run python -c "import cv2, sklearn, fastapi; print('environment ready')"
```

## Cara menjalankan aplikasi
```bash
uv run uvicorn app.main:app --reload
# buka http://127.0.0.1:8000
```
Endpoint: `GET /api/health`, `GET /api/metrics`, `POST /api/predict`
(detail lengkap di `docs/API_CONTRACT.md`).

## Cara menjalankan pipeline dataset
```bash
uv run python -m ml.prepare_dataset --stage manifest  # T04/T06/T07: inventaris + manifest
uv run python -m ml.prepare_dataset --stage split     # T08: kelompok + split 70/15/15
uv run python -m ml.prepare_dataset --stage patch     # T09: crop + resize + augmentasi train
uv run python -m ml.prepare_dataset                   # semua tahap
uv run python -m ml.qc                                # T10: quality control patch
uv run pytest tests -q                                # T11: test pipeline dataset
```

## Cara menjalankan Fase C
```bash
uv run python -m ml.build_features   # T19: ekstraksi fitur (152 dim) untuk 3 split
uv run python -m ml.train            # T20-T25: tuning, perbandingan, evaluasi test, simpan model
```

## Test
```bash
uv run pytest -v                            # seluruh test
uv run pytest tests/test_api.py tests/test_predict.py -v
```

## Struktur
```
configs/    konfigurasi eksperimen (YAML)
ml/         pipeline inti (anotasi, dataset, crop, QC, fitur, training, inferensi)
app/        backend FastAPI + frontend statis (HTML/CSS/JS)
notebooks/  eksplorasi dataset & QC cropping
tests/      unit test (dataset, fitur, model, prediksi, API, frontend)
docs/       API contract, methodology, data dictionary
archive/    data mentah, patch hasil crop, fitur, manifest
artifacts/  model terlatih, metrik, metadata
reports/    figure, tabel hasil, catatan smoke test
```

## Sumber dataset dan lisensi
- RDD2020: Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y.
  (2021). *RDD2020: An annotated image dataset for automatic road damage
  detection using deep learning.* Data in Brief, 36, 107133.
  DOI: [10.1016/j.dib.2021.107133](https://doi.org/10.1016/j.dib.2021.107133)
- Unduhan: Mendeley Data, DOI
  [10.17632/5ty2wb6gvg.1](https://doi.org/10.17632/5ty2wb6gvg.1) —
  lisensi **CC BY-NC 3.0**. Dataset mentah tidak di-commit; unduh manual lalu
  letakkan di `archive/raw/rdd2020/` dengan struktur `train|test1|test2/<negara>/`.
- Referensi metode: Hoang, N.-D., Huynh, T.-C., & Tran, V.-D. (2021).
  *Computer Vision-Based Patched and Unpatched Pothole Classification Using
  Machine Learning Approach Optimized by Forensic-Based Investigation
  Metaheuristic.* Complexity, 2021, 3511375.
  DOI: [10.1155/2021/3511375](https://doi.org/10.1155/2021/3511375)

## Keterbatasan
- Input adalah **patch/crop satu kerusakan**, bukan deteksi/lokalisasi
  full-frame dan bukan sistem real-time.
- Hanya empat kelas (D00/D10/D20/D40); label lain dibuang per objek.
- Hanya subset `train` RDD2020 yang beranotasi; `test1/test2` tidak punya ground
  truth publik.
- Baseline SVM belum memakai patch augmentasi.
- SVM tidak terkalibrasi: `decision_scores` bukan probabilitas.
- Rencana pengembangan: sliding window/region proposal + NMS untuk lokalisasi,
  kelas NORMAL, dan perbandingan descriptor tambahan (HOG/LBP) sebagai
  eksperimen terpisah.

## Detail data
Lihat `docs/DATA_DICTIONARY.md` untuk struktur dataset, arti kolom CSV,
aturan validasi, dan cara split anti-leakage. Spesifikasi fitur dan eksperimen
ada di `docs/METHODOLOGY.md`; kontrak endpoint di `docs/API_CONTRACT.md`.
