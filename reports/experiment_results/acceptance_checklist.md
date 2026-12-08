# Checklist Penerimaan End-to-End (T35)

Tanggal pemeriksaan: 8 Desember 2026.

| Butir | Status | Bukti |
|---|---|---|
| Seluruh test suite lulus | ✅ | `85 passed` (`python -m pytest tests -q`) |
| Split anti-leakage | ✅ | 12.195 gambar, 11.294 grup; 0 gambar/grup di >1 split (`archive/manifests/splits.csv`) |
| Model final berasal dari eksperimen yang dilaporkan | ✅ | `artifacts/metadata/model_metadata.json` → C5 + RBF, 152 fitur, seed 42 |
| Metrik test konsisten dengan metadata | ✅ | macro F1 0,8191 di `metrics.json` dan `model_metadata.json` |
| Scaler di dalam pipeline | ✅ | `Pipeline(StandardScaler, SVC)`; diuji `tests/test_train.py` |
| Fitur prediksi = fitur training | ✅ | `ml.predict` membandingkan `feature_names` dengan metadata; diuji `tests/test_predict.py` |
| Test dievaluasi satu kali | ✅ | `ml.train` mengevaluasi test hanya setelah model dipilih dari validation |
| API berjalan | ✅ | health/metrics 200; `POST /api/predict` mengembalikan D00/D10/D20/D40 |
| UI menyebut input adalah patch | ✅ | teks halaman + `tests/test_frontend.py` |
| Error input terkontrol | ✅ | 400/413/415/422/503 di `tests/test_api.py` |
| `decision_scores` bukan confidence | ✅ | response & UI tidak memakai kata confidence/probability |
| README dapat diikuti | ✅ | setup `uv sync --dev`, pipeline, training, API, test terdokumentasi |
| Link dataset/lisensi dicantumkan | ✅ | README: DOI RDD2020 + lisensi CC BY-NC 3.0 |
| Keterbatasan dicatat | ✅ | README, `docs/PROJECT_SCOPE.md`, `docs/METHODOLOGY.md` |
| Tag/rilis Git | ⏳ diserahkan ke pengguna | Repo milik anggota lain; jangan commit/push otomatis |

## Catatan
- Model dan patch/fitur besar tidak di-commit (lihat `.gitignore` untuk
  `artifacts/models/`, `archive/raw|processed|features/`).
- `uv.lock` disertakan agar environment dapat direproduksi.
- Langkah sebelum rilis: review perubahan, commit, lalu buat tag (mis.
  `v1.0.0`) dan jalankan ulang `uv sync --dev && uv run pytest -v` di clone
  bersih.

## Keterbatasan rilis
Klasifikasi **patch** empat kelas (D00/D10/D20/D40) dari tiga negara RDD2020;
bukan deteksi lokasi full-frame, bukan real-time, dan bukan probabilitas
terkalibrasi.
