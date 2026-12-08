# Data Dictionary — RDD2020 (Fase B)

## 1. Sumber data
- Dataset: RDD2020 (Road Damage Dataset 2020), mentah di `archive/raw/rdd2020/`.
- Struktur mentah: `<split>/<country>/images/*.jpg` + `<split>/<country>/annotations/xmls/*.xml`
- Split tersedia: `train`, `test1`, `test2` (hanya `train` yang punya anotasi XML).
- Negara: `Czech`, `India`, `Japan` — ketiganya lengkap pada `train`.
- `train/label_map.pbtxt` memuat pemetaan id → nama kelas: 1=D00, 2=D10, 3=D20, 4=D40.

Inventaris train (dapat dibuat ulang lewat `archive/manifests/inventory.csv`):

| Negara | Gambar | XML |
|---|---|---|
| Czech | 2.829 | 2.829 |
| India | 7.706 | 7.706 |
| Japan | 10.506 | 10.506 |
| **Total** | **21.041** | **21.041** |

`test1` (2.631 gambar) dan `test2` (2.664 gambar) **tidak memiliki XML**, sehingga
tidak dapat dipakai untuk supervised learning maupun evaluasi internal.

## 2. Kelas label
| Kode | Jenis kerusakan | Keterangan |
|---|---|---|
| D00 | Longitudinal crack | retak memanjang searah jalan |
| D10 | Transverse crack | retak melintang |
| D20 | Alligator crack | retak buaya/berbentuk jaring |
| D40 | Pothole | lubang pada permukaan jalan |

Label lain yang muncul di XML mentah: `D44`, `D43`, `D50`, `D01`, `D11`, `D0w0`.
Label tersebut **tidak dipakai**, tetapi hanya **objeknya** yang dibuang — gambar
tetap dipakai selama masih memiliki objek D00/D10/D20/D40.

## 3. Format anotasi XML (PASCAL VOC)
```xml
<annotation>
  <folder>images</folder>
  <filename>Czech_000006.jpg</filename>
  <size><depth>3</depth><width>600</width><height>600</height></size>
  <object>
    <name>D00</name>
    <bndbox><xmin>141</xmin><ymin>405</ymin><xmax>166</xmax><ymax>472</ymax></bndbox>
  </object>
</annotation>
```
Elemen yang dipakai: `filename`, `size.width`, `size.height`, `size.depth`, dan per
`object`: `name` + `bndbox` (xmin/ymin/xmax/ymax).

## 4. Aturan validasi (T05/T06)
Penolakan terjadi pada dua tingkat:

**A. Tingkat gambar** (seluruh gambar tidak dipakai):
1. gambar tidak ditemukan / nama file tidak cocok dengan XML;
2. ukuran XML ≠ ukuran citra sebenarnya, atau citra tidak bisa dibuka;
3. tidak ada objek kelas target (tidak berlabel, atau hanya label non-target);
4. XML rusak/tidak bisa di-parse.

**B. Tingkat objek** (hanya objek itu yang dilewati; gambar tetap dipakai):
5. `class_id` bukan D00/D10/D20/D40;
6. bbox terbalik/kosong (`xmax<=xmin` atau `ymax<=ymin`);
7. bbox keluar batas citra;
8. bbox terlalu kecil (sisi terpendek < `min_bbox_side`, default 16 px).

Semua penolakan dicatat di `archive/manifests/rejected_samples.csv` beserta alasannya.
Karena penolakan dapat terjadi per objek, satu nama file **boleh** muncul di
`rejected_samples.csv` sekaligus di `annotations.csv` (objek lain tetap valid).

## 5. Artefak keluaran
| File | Isi |
|---|---|
| `archive/manifests/inventory.csv` | jumlah gambar & XML per subset/negara (T04) |
| `archive/manifests/annotations.csv` | master tabel: 1 baris per objek target (bbox + label + path) |
| `archive/manifests/rejected_samples.csv` | sampel/objek yang ditolak + alasannya |
| `archive/manifests/splits.csv` | pemetaan `image_id` → `group_id` → `train/validation/test` |
| `archive/manifests/patches.csv` | metadata semua patch hasil crop |
| `archive/processed/patches/<split>/<class>/*.jpg` | patch citra siap dilatih |

### Kolom `annotations.csv`
`image_id, split, country, path_image, path_xml, class_id, bbox_xmin, bbox_ymin,
bbox_xmax, bbox_ymax, width, height, object_index`

`image_id` berbentuk `<country>/<stem>` (contoh `Czech/Czech_000006`) agar unik —
RDD2020 memakai penomoran per negara sehingga stem saja bisa bentrok.
`split` pada kolom ini selalu `train` (asal subset RDD2020, bukan split 70/15/15).

### Kolom `splits.csv`
`image_id, group_id, split`

- `image_id`: kunci gambar sumber (`<country>/<stem>`).
- `group_id`: ID kelompok gambar. Gambar yang identik (SHA-1 sama) atau
  near-duplicate (dHash, Hamming ≤ `near_dup_hamming`) mendapat `group_id` sama,
  sehingga dijamin berada pada split yang sama.
- `split`: `train` / `validation` / `test`.

### Kolom `patches.csv`
`patch_path, split, class_id, country, source_image_id, object_index, bbox_xmin,
bbox_ymin, bbox_xmax, bbox_ymax, patch_width, patch_height, is_augmented`

- `source_image_id` sama dengan `image_id` di `splits.csv`.
- `is_augmented`: 0 = patch asli, 1 = hasil flip/rotasi (hanya pada train).

## 6. Split & anti-leakage (T08)
- Split dilakukan **per kelompok gambar**, bukan per patch → semua patch dari
  satu gambar (dan gambar duplikatnya) berada di split yang sama.
- Exact-duplicate: isi file identik digabung lewat SHA-1.
- Near-duplicate: dHash 64-bit, jarak Hamming ≤ 6 (dapat diubah di
  `configs/base.yaml`; 0 = nonaktif). Ini penting karena RDD2020 berisi frame
  berurutan dari video yang tampak hampir sama.
- Rasio 70% train / 15% validation / 15% test, seed 42 (`configs/base.yaml`).
- Split stratified per kelas dominan kelompok agar keempat kelas hadir di semua
  split.
- Diverifikasi oleh `ml.dataset.assert_no_leakage()` dan
  `assert_no_group_leakage()`.

## 7. Preprocessing patch (T09)
- Crop bbox dengan margin `bbox_padding` (default 10% ukuran bbox), di-clip ke
  batas citra.
- Resize **mempertahankan rasio aspek** ke `patch_size x patch_size`
  (default 128): sisi terpanjang diskalakan, sisa ruang diisi replikasi piksel
  tepi (bukan bar hitam) agar fitur warna/GLCM tidak terdistorsi.
- Interpolasi `INTER_AREA` saat memperkecil, `INTER_LINEAR` saat memperbesar.
- Disimpan JPEG kualitas 95.
- Augmentasi (flip horizontal + rotasi 90°) **hanya untuk split train**
  (`preprocess.augment_train`), tidak pernah untuk validation/test.
- Nama file: `<stem>_<country>_<object_index>[_<augmentasi>].jpg`.

## 8. Hasil pipeline (data lengkap 3 negara)
| Tahap | Hasil |
|---|---|
| Gambar dengan objek target | 12.195 (Czech 1.072 · India 3.223 · Japan 7.900) |
| Objek target | 25.045 (D00 6.592 · D10 4.446 · D20 8.380 · D40 5.627) |
| Objek di-crop | 24.318 (727 objek dibuang karena bbox < 16 px) |
| Kelompok gambar | 11.294 (901 gambar tergabung karena duplikat/near-duplikat) |
| Gambar per split | train 8.675 · validation 1.768 · test 1.752 |
| Patch final | 59.144 (train 52.239 = 17.413 asli + 34.826 augmentasi; validation 3.424; test 3.481) |
| QC (T10) | 7.056 patch ditandai "nyaris seragam" (11,9%) — dicatat, tidak dihapus |

Objek per kelas per split (patch asli, tanpa augmentasi):

| Split | D00 | D10 | D20 | D40 | Total |
|---|---|---|---|---|---|
| train | 4.613 | 2.810 | 6.022 | 3.968 | 17.413 |
| validation | 946 | 550 | 1.191 | 737 | 3.424 |
| test | 947 | 602 | 1.167 | 765 | 3.481 |

## 9. Cara membangun ulang
```bash
python -m ml.prepare_dataset --stage manifest   # inventaris + manifest + validasi
python -m ml.prepare_dataset --stage split      # kelompok + split 70/15/15
python -m ml.prepare_dataset --stage patch      # crop + resize + augmentasi train
python -m ml.qc                                 # QC patch (T10)
python -m pytest tests -q                       # tes pipeline (T11)
```
