# Kontrak API — Klasifikasi Patch Kerusakan Jalan (T26)

Disepakati untuk backend FastAPI (`app/main.py`) dan frontend (`app/static/`).
Semua response berformat JSON kecuali `GET /` (HTML).

Base URL lokal: `http://127.0.0.1:8000`

## 1. `GET /api/health`

Memeriksa status server dan model.

**200 OK**
```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "SVM RBF (C5_color_glcm_ltp)",
  "classes": ["D00", "D10", "D20", "D40"],
  "error": null
}
```
Bila artefak model belum ada: `status` = `"degraded"`, `model_loaded` = `false`,
`model_name` = `null`, `classes` = `[]`, `error` berisi pesan.

## 2. `GET /api/metrics`

Mengembalikan metrik test model final (dibaca dari `artifacts/metrics/metrics.json`).

**200 OK**
```json
{
  "model": {
    "name": "SVM RBF (C5_color_glcm_ltp)",
    "scenario": "C5_color_glcm_ltp",
    "kernel": "rbf",
    "n_features": 152,
    "classes": ["D00", "D10", "D20", "D40"],
    "created_at": "2026-12-08T11:19:51+00:00"
  },
  "test": {
    "accuracy": 0.8107,
    "macro_f1": 0.8191,
    "macro_precision": 0.8167,
    "macro_recall": 0.8236,
    "n_samples": 3481,
    "per_class": {
      "D00": {"precision": 0.7636, "recall": 0.7709, "f1": 0.7672, "support": 947}
    },
    "confusion_matrix": [[...]],
    "labels": ["D00", "D10", "D20", "D40"]
  }
}
```
**503 Service Unavailable** bila `metrics.json` belum ada.

## 3. `POST /api/predict`

Menerima **satu file gambar patch** (multipart/form-data, field `file`).

- Format: JPG, JPEG, PNG.
- Ukuran maksimum: **5 MB**.
- Isi gambar: satu crop kerusakan (bukan foto jalan penuh).
- Dimensi minimum patch: **16×16 piksel**.

**200 OK**
```json
{
  "predicted_class": "D40",
  "class_name": "Pothole (lubang)",
  "class_description": "Lubang pada permukaan perkerasan jalan.",
  "model_name": "SVM RBF (C5_color_glcm_ltp)",
  "decision_scores": [
    {"class_id": "D00", "score": -0.7312},
    {"class_id": "D10", "score": -0.4021},
    {"class_id": "D20", "score": 0.1155},
    {"class_id": "D40", "score": 1.2046}
  ]
}
```

`decision_scores` adalah **skor keputusan SVM** (jarak terhadap hyperplane),
bukan probabilitas. Nilai tidak berjumlah 1 dan **tidak boleh** ditampilkan
sebagai "confidence" atau persentase.

### Status error
| Status | Kondisi | Contoh `detail` |
|---|---|---|
| 400 | file kosong | `"file kosong"` |
| 400 | gambar rusak / bukan gambar | `"file gambar rusak atau bukan gambar yang valid"` |
| 413 | ukuran > 5 MB | `"ukuran file melebihi batas 5 MB"` |
| 415 | ekstensi/MIME tidak didukung | `"tipe file tidak didukung; gunakan JPG, JPEG, atau PNG"` |
| 422 | patch terlalu kecil | `"patch terlalu kecil (8x8); minimal 16x16 piksel"` |
| 500 | model tidak kompatibel dengan fitur | `"model dan fitur tidak kompatibel; latih ulang model"` |
| 503 | model belum tersedia | `"model belum tersedia; jalankan training lalu mulai ulang server"` |

Format error (bawaan FastAPI):
```json
{"detail": "pesan kesalahan"}
```

## 4. `GET /` dan aset statis
- `GET /` → `app/static/index.html`.
- `GET /static/styles.css`, `GET /static/app.js` → aset frontend.

## 5. Aturan integrasi
1. Frontend hanya memanggil `/api/*`; tidak ada logika fitur di JavaScript.
2. Backend memakai `ml.predict.PatchPredictor` → `ml.features.extract_features`
   yang sama dengan training; urutan `feature_names` diverifikasi terhadap
   metadata model.
3. Label yang mungkin: `D00`, `D10`, `D20`, `D40`.
4. Input adalah **patch manual**, bukan deteksi/lokalisasi full-frame.
5. Tidak ada field probabilitas/confidence pada response.
