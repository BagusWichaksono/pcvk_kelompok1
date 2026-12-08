# Methodology — Klasifikasi Kerusakan Jalan dengan Fitur Warna, GLCM, LTP + SVM

Dokumen ini adalah spesifikasi yang mengikat untuk Fase C (T12–T25).
Semua parameter di sini juga tersimpan di `configs/experiment.yaml`; bila
keduanya berbeda, `configs/experiment.yaml` adalah acuan yang dijalankan.

## 1. Data dan split
- Dataset: RDD2020, hanya subset `train` yang memiliki anotasi XML.
- Patch dibentuk dari bounding box berlabel D00/D10/D20/D40 (lihat
  `docs/DATA_DICTIONARY.md`).
- Split 70/15/15 dilakukan **per kelompok gambar** (bukan per patch), dengan
  penggabungan exact-duplicate (SHA-1) dan near-duplicate (dHash, Hamming ≤ 6).
- Baseline SVM memakai **patch asli** (`is_augmented = 0`); patch augmentasi
  tetap tersedia di `archive/processed/` tetapi tidak dipakai pada baseline agar
  perbandingan antar-skenario adil.
- QC "nyaris seragam" hanya **ditandai**, tidak dihapus (`exclude_qc_flagged:
  false`). Alasannya: patch pothole pada aspal halus memang rendah variansi;
  membuangnya akan mengurangi kelas D40/D10 secara sistematis. Daftar patch
  ditandai tersedia di `archive/manifests/rejected_samples_qc.csv`.

## 2. Preprocessing patch (T13)
Input API adalah citra **BGR uint8** (hasil `cv2.imread`), satu kerusakan per
patch. Pada pipeline dataset patch sudah 128×128; pada API, `extract_features`
tidak melakukan resize ulang agar training dan prediksi identik.

- Crop: bbox + margin 10% (`preprocess.bbox_padding`), clip ke batas citra.
- Resize: mempertahankan rasio aspek (letterbox), sisa ruang diisi replikasi
  piksel tepi; interpolasi `INTER_AREA` saat mengecil.
- Bbox dengan sisi terpendek < 16 px dibuang.
- Konversi warna: BGR → RGB untuk statistik warna, BGR → grayscale untuk
  GLCM dan LTP.
- Validasi: array kosong, bukan numpy, atau jumlah kanal ≠ 3/1 ditolak dengan
  error terkontrol.

## 3. Fitur inti (152 dimensi)

### 3.1 Statistik warna RGB — 18 fitur (T14)
Untuk setiap kanal R, G, B dihitung 6 statistik dengan urutan tetap:

| Statistik | Definisi |
|---|---|
| `mean` | rata-rata intensitas kanal (0–255) |
| `std` | simpangan baku populasi |
| `skewness` | momen ketiga terstandardisasi; 0 bila std = 0 |
| `kurtosis` | **excess** kurtosis (momen keempat − 3); 0 bila std = 0 |
| `entropy` | entropi histogram 256 bin, basis 2 |
| `range` | `max − min` |

Nama: `color_<R|G|B>_<statistik>` (contoh `color_R_mean`). Nilai non-finite
diganti 0.

### 3.2 GLCM — 16 fitur (T15)
- Grayscale 8-bit dikuantisasi ke **16 level** (`floor(gray × 16 / 256)`).
- Jarak **1 piksel**, empat arah: **0°, 45°, 90°, 135°**.
- Matriks simetris dan dinormalisasi (jumlah = 1).
- Properti per arah: **ASM**, **contrast**, **correlation**, **entropy**.
- Correlation = 0 bila salah satu simpangan baku marginal 0 (mis. citra
  konstan), sehingga tidak ada NaN.
- Nama: `glcm_<arah>_<properti>` (contoh `glcm_45_contrast`).

### 3.3 Local Ternary Pattern (LTP) — 118 fitur (T16)
- Grayscale, radius **1**, **8 tetangga**, ambang **±5** level.
- Pola upper: bit 1 bila tetangga > pusat + 5; pola lower: bit 1 bila
  tetangga < pusat − 5.
- Pemetaan **uniform**: kode dengan ≤ 2 transisi bit dipetakan ke 58 bin,
  sisanya ke 1 bin → **59 bin per pola**.
- Histogram upper dan lower dinormalisasi L1, lalu digabung: **59 + 59 = 118**.
- Nama: `ltp_upper_<0–58>` dan `ltp_lower_<0–58>`.

Implementasi tim memang mereproduksi dimensi 118 (59 upper + 59 lower) dengan
definisi di atas, sehingga angka tersebut boleh diklaim — dengan catatan
parameternya (radius 1, ambang 5, uniform) ikut dilaporkan.

### 3.4 Ekstensi opsional (tidak dipakai baseline)
HOG dan LBP **tidak** termasuk baseline. Keduanya hanya boleh diuji sebagai
eksperimen ekstensi terpisah setelah baseline stabil, dengan konfigurasi dan
hasil yang dicatat terpisah.

## 4. Skenario eksperimen (T20)
| Kode | Descriptor | Dimensi |
|---|---|---|
| C1 | Color | 18 |
| C2 | GLCM | 16 |
| C3 | LTP | 118 |
| C4 | Color + GLCM | 34 |
| C5 | Color + GLCM + LTP (utama) | 152 |

Setiap skenario diuji dengan kernel **Linear** dan **RBF** (10 konfigurasi).

## 5. Pipeline dan tuning SVM (T21/T22)
- `Pipeline(StandardScaler, SVC)`; scaler selalu di dalam pipeline sehingga
  tidak ada kebocoran statistik ke validation/test.
- `class_weight = balanced` karena D10 paling sedikit.
- Tuning hanya pada **train**:
  - Linear: `C ∈ {0.1, 1, 10}`
  - RBF: `C ∈ {1, 10}` × `gamma ∈ {scale, 0.01}`
- Cross-validation: `StratifiedGroupKFold(n_splits=3, shuffle=True,
  random_state=42)` dengan `source_image_id` sebagai `groups`.
- Skor utama: **macro F1**.

## 6. Pemilihan model dan evaluasi (T23/T24)
1. Setiap kandidat dievaluasi pada **validation** (macro F1, accuracy,
   precision/recall/F1 per kelas, waktu).
2. Kandidat terpilih = macro F1 validation tertinggi; tie-break CV macro F1
   lalu jumlah fitur lebih sedikit.
3. Model terpilih di-*refit* pada **train + validation**.
4. **Test dievaluasi satu kali**; setelah hasil test dilihat, model tidak
   diubah tanpa eksperimen/split baru.
5. Metrik final: accuracy, macro precision/recall/F1, classification report,
   confusion matrix, dan metrik per negara.

## 7. Artefak
| Artefak | Lokasi |
|---|---|
| Feature matrix | `archive/features/{train,validation,test}.npz` |
| Skema fitur | `archive/features/feature_schema.json` |
| Perbandingan kandidat | `reports/experiment_results/comparison.csv`, `summary.md` |
| Metrik test | `artifacts/metrics/metrics.json`, `classification_report.csv`, `metrics_per_country.json` |
| Confusion matrix | `reports/figures/confusion_matrix.png` |
| Model | `artifacts/models/road_damage_svm.joblib` |
| Metadata model | `artifacts/metadata/model_metadata.json` |

## 8. Reproduksi
```bash
python -m ml.build_features                    # T19
python -m ml.train                             # T20-T25
python -m pytest tests -q                      # T11/T18
```

## 9. Keterbatasan yang harus disebut di laporan
- Hanya patch berlabel; `test1/test2` RDD2020 tidak punya ground-truth.
- Augmentasi train belum dipakai pada baseline SVM.
- 11,7% patch asli ditandai "nyaris seragam" oleh QC; tidak dibuang, tetapi
  keberadaannya dilaporkan.
- Label non-target (D44, D43, D50, D01, D11, D0w0) dibuang per objek.
- SVM tidak menghasilkan probabilitas terkalibrasi; API tidak boleh menampilkan
  "confidence" dari `decision_function`.
