# Smoke Test UI — Fase D (T33)

Tanggal: 8 Desember 2026
Lingkungan: macOS, Python 3.12, `.venv` proyek, uvicorn lokal.

## 1. Server dan endpoint
```bash
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

| Uji | Hasil |
|---|---|
| `GET /api/health` | 200, `model_loaded=true`, `SVM RBF (C5_color_glcm_ltp)` |
| `GET /api/metrics` | 200, accuracy 0,8107 · macro F1 0,8191 · 3.481 sampel |
| `GET /` | 200, halaman HTML tampil |
| `GET /static/styles.css`, `/static/app.js` | 200 |

## 2. Alur unggah → prediksi → hasil (browser)
UI dibuka di Chromium melalui browser OpenCode, lalu satu patch **dari split
train** diunggah per kelas (bukan test set, agar test tetap hanya untuk metrik).
Contoh yang dipilih adalah contoh yang memang diprediksi benar untuk
memperlihatkan alur normal:

| Patch | Prediksi | Hasil |
|---|---|---|
| `train/D00/Japan_005794_Japan_00.jpg` | D00 | benar |
| `train/D10/Japan_010519_Japan_03.jpg` | D10 | benar |
| `train/D20/Japan_006825_Japan_01.jpg` | D20 | benar |
| `train/D40/India_001932_India_00.jpg` | D40 | benar |

Screenshot alur lengkap (preview, hasil, skor keputusan, tabel metrik):
`reports/figures/ui_hasil_prediksi.jpg`.

- Status loading tampil saat request berjalan, lalu berubah "Selesai."
- Preview gambar dan nama file/ukuran tampil sebelum klasifikasi.
- Skor keputusan ditampilkan sebagai angka + bar, dengan teks bahwa itu
  **bukan probabilitas/confidence**.
- Console browser: **0 error** selama alur.

## 3. Penanganan error
Diuji lewat `curl` ke server yang sama dan otomatis di `tests/test_api.py`:

| Kasus | Status |
|---|---|
| File bukan gambar (isi rusak) | 400 |
| File `.txt` / non-image | 415 |
| File > 5 MB | 413 |
| Patch < 16×16 | 422 |
| Model belum tersedia | 503 (health `degraded`) |

## 4. Tampilan responsif
- CSS memiliki breakpoint `@media (max-width: 640px)` untuk kartu, preview,
  ringkasan metrik, dan daftar kelas (diverifikasi `tests/test_frontend.py`).
- Layout desktop terverifikasi lewat screenshot. Uji perangkat fisik/ponsel
  belum dilakukan; perilaku mengandalkan media query dan layout grid/flex.

## 5. Catatan metodologi
- Test split tidak dipakai untuk memilih model maupun mengubah hyperparameter;
  patch train hanya dipakai untuk smoke test tampilan.
- Hasil klasifikasi adalah bantuan, bukan diagnosis teknis jalan.
