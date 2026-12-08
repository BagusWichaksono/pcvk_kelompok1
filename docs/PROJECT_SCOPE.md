# Project Scope — Klasifikasi Patch Kerusakan Jalan (RDD2020)

## Tujuan
Membangun pipeline computer vision klasik yang mengklasifikasikan **satu crop
(patch) kerusakan jalan** ke salah satu dari empat kelas RDD2020:

| Kode | Kelas |
|---|---|
| D00 | Longitudinal crack (retak memanjang) |
| D10 | Transverse crack (retak melintang) |
| D20 | Alligator crack (retak buaya) |
| D40 | Pothole (lubang) |

Fitur: statistik warna RGB (18) + GLCM (16) + uniform LTP (118) = 152 dimensi.
Klasifier: SVM Linear dan RBF, dengan `StandardScaler` di dalam pipeline.

## Dalam cakupan
- Dataset RDD2020 subset `train` yang beranotasi XML (Czech, India, Japan).
- Split group-aware 70/15/15 berdasarkan `source_image_id` (anti-leakage).
- Crop patch dari bounding box, resize letterbox 128×128, QC patch.
- Ekstraksi fitur, tuning SVM group-aware pada train, evaluasi sekali pada test.
- Backend FastAPI + halaman web upload patch, endpoint health/metrics/predict.
- Automated test untuk dataset, fitur, model, prediksi, API, dan frontend.

## Di luar cakupan (versi pertama)
- Deteksi/lokalisasi objek full-frame (bounding box) dan sistem real-time.
- Kelas NORMAL / non-kerusakan.
- Prediksi `test1`/`test2` RDD2020 sebagai evaluasi berlabel (tidak ada XML).
- Probabilitas/confidence terkalibrasi (SVM hanya memberi decision score).
- Augmentasi pada baseline SVM; HOG/LBP sebagai eksperimen ekstensi terpisah.

## Batasan yang harus disampaikan
- Input adalah patch manual, bukan foto jalan penuh.
- Performa dilaporkan dari test split internal; tidak boleh diubah setelah test
  dievaluasi.
- Distribusi kelas dan negara tidak seimbang; macro F1 dan metrik per kelas
  wajib dilaporkan, bukan hanya accuracy.
- Model bergantung pada domain kamera/jalan tiap negara.

## Serah-terima
- Kode: `ml/`, `app/`, `tests/`, `configs/`.
- Data/manifest: `archive/manifests/`, patch & fitur (gitignored, dapat dibuat
  ulang).
- Artefak model & metrik: `artifacts/`.
- Laporan: `reports/experiment_results/`, `reports/figures/`.
- Dokumentasi: `README.md`, `docs/DATA_DICTIONARY.md`, `docs/METHODOLOGY.md`,
  `docs/API_CONTRACT.md`, dokumen ini.
