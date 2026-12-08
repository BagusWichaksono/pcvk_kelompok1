# Hasil Fase C — Evaluasi Model Final

Model terpilih: **C5 (Color + GLCM + LTP, 152 fitur) + SVM RBF**
(`C=10`, `gamma=scale`, `class_weight=balanced`), dipilih dari **macro F1
validation** (0,8206) tanpa melihat test.

## 1. Hasil test (dievaluasi satu kali, seed 42)

| Metrik | Nilai |
|---|---|
| Accuracy | **0,8107** |
| Macro precision | 0,8167 |
| Macro recall | 0,8236 |
| Macro F1 | **0,8191** |
| Weighted F1 | 0,8106 |
| Jumlah sampel | 3.481 |

| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| D00 (retak memanjang) | 0,7636 | 0,7709 | 0,7672 | 947 |
| D10 (retak melintang) | 0,8975 | 0,9020 | **0,8998** | 602 |
| D20 (retak buaya) | 0,8382 | 0,7678 | 0,8014 | 1.167 |
| D40 (lubang) | 0,7673 | 0,8536 | 0,8082 | 765 |

Confusion matrix: `reports/figures/confusion_matrix.png`.

## 2. Hasil per negara

| Negara | n | Accuracy | Macro F1 | Catatan |
|---|---|---|---|---|
| Czech | 299 | 0,8428 | 0,7692 | D20/D40 lemah (support kecil: 31 dan 32) |
| India | 856 | 0,7699 | 0,6460 | D10 sangat lemah (hanya 17 sampel test) |
| Japan | 2.326 | 0,8216 | 0,8207 | paling stabil, mewakili 2/3 test |

Penurunan macro F1 India hampir seluruhnya berasal dari **D10 (17 sampel)**;
negara asal tetap memengaruhi performa (domain shift kamera/jalan).

## 3. Perbandingan skenario (validation macro F1)

| Skenario | Linear | RBF |
|---|---|---|
| C1 Color (18) | 0,4241 | 0,5292 |
| C2 GLCM (16) | 0,7074 | 0,7521 |
| C3 LTP (118) | 0,7244 | 0,7817 |
| C4 Color+GLCM (34) | 0,7586 | 0,7793 |
| **C5 Color+GLCM+LTP (152)** | 0,7978 | **0,8206** |

Temuan:
1. **Kernel RBF selalu lebih baik** dari Linear pada semua skenario.
2. **LTP menyumbang paling besar**: C3 (118 fitur) mengalahkan C4 (34 fitur),
   dan penambahan LTP ke Color+GLCM menaikkan validation macro F1 dari 0,7793
   → 0,8206.
3. **Warna saja tidak cukup** (0,43–0,53); warna berguna sebagai pelengkap.
4. GLCM 16 fitur sudah jauh di atas baseline warna, dengan biaya fitur kecil.

## 4. Keterbatasan
- Patch augmentasi tidak dipakai pada baseline; belum diuji apakah menaikkan
  performa.
- 11,7% patch asli ditandai QC "nyaris seragam" dan tetap dipakai (lihat
  `docs/METHODOLOGY.md`).
- D10 India hanya 17 sampel test → metrik tidak stabil; jangan menyimpulkan
  model gagal mengenali D10 secara umum (D10 keseluruhan F1 0,90).
- SVM tidak terkalibrasi; API tidak boleh menampilkan probabilitas/confidence
  dari `decision_function`.
- Hasil test tidak boleh dipakai untuk mengubah model tanpa split baru.

## 5. Artefak
- `artifacts/models/road_damage_svm.joblib`
- `artifacts/metadata/model_metadata.json`
- `artifacts/metrics/metrics.json`, `classification_report.csv`,
  `metrics_per_country.json`
- `reports/experiment_results/comparison.csv`, `summary.md`
