# Data Dictionary — RDD2020 (Fase B)

## 1. Sumber data
- Dataset: RDD2020 (Road Damage Dataset 2020), mentah di `archive/raw/rdd2020/`.
- Struktur mentah: `<split>/<country>/images/*.jpg` + `<split>/<country>/annotations/xmls/*.xml`
- Split tersedia: `train`, `test1`, `test2` (hanya `train` yang punya anotasi XML).
- Negara: `Czech`, `India`, `Japan` (folder `train/Japan` **tanpa** anotasi → dilewati).
- `train/label_map.pbtxt` memuat pemetaan id → nama kelas: 1=D00, 2=D10, 3=D20, 4=D40.

## 2. Kelas label
| Kode | Jenis kerusakan | Keterangan |
|---|---|---|
| D00 | Longitudinal crack | retak memanjang searah jalan |
| D10 | Transverse crack | retak melintang |
| D20 | Alligator crack | retak buaya/berbentuk jaring |
| D40 | Pothole | lubang pada permukaan jalan |

Label lain yang muncul di XML mentah dan **ditolak** pada Fase B:
`D44`, `D01`, `D43`, `D11`, `D50`, `D0w0` (tidak termasuk 4 kelas target).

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

## 4. Aturan validasi (T06)
Sampel ditolak (dicatat di `archive/manifests/rejected_samples.csv`) jika:
1. gambar tidak ditemukan / nama file tidak cocok dengan XML;
2. ukuran XML ≠ ukuran citra sebenarnya, atau citra tidak bisa dibuka;
3. tidak ada objek berlabel;
4. `class_id` bukan D00/D10/D20/D40;
5. bbox terbalik/kosong (`xmax<=xmin` atau `ymax<=ymin`);
6. bbox keluar batas citra.

## 5. Artefak keluaran
| File | Isi |
|---|---|
| `archive/manifests/annotations.csv` | master tabel: 1 baris per objek (bbox + label + path) |
| `archive/manifests/rejected_samples.csv` | sampel yang ditolak + alasannya |
| `archive/manifests/splits.csv` | pemetaan `image_id` → `train/validation/test` |
| `archive/manifests/patches.csv` | metadata semua patch hasil crop |
| `archive/processed/patches/<split>/<class>/*.jpg` | patch citra siap dilatih |

### Kolom `annotations.csv`
`image_id, split, country, path_image, path_xml, class_id, bbox_xmin, bbox_ymin,
bbox_xmax, bbox_ymax, width, height, object_index`

`image_id` berbentuk `<country>/<stem>` (contoh `Czech/Czech_000006`) agar unik —
RDD2020 memakai penomoran per negara sehingga stem saja bisa bentrok.

### Kolom `patches.csv`
`patch_path, split, class_id, country, source_image_id, object_index, bbox_xmin,
bbox_ymin, bbox_xmax, bbox_ymax, patch_width, patch_height, is_augmented`

## 6. Split & anti-leakage (T08)
- Split dilakukan **per image_id**, bukan per patch → semua patch dari satu gambar
  berada di split yang sama.
- Exact-duplicate (isi file identik) digabung ke kelompok yang sama sebelum split.
- Rasio 70% train / 15% validation / 15% test, seed dari `configs/base.yaml`.
- Diverifikasi oleh `ml.dataset.assert_no_leakage()`.

## 7. Preprocessing patch (T09)
- Crop bbox dengan padding 10% dari ukuran bbox, di-clip ke batas citra.
- Resize ke `patch_size x patch_size` (default 128, lihat config), interpolasi area.
- Disimpan JPEG kualitas 95.
- Augmentasi (flip horizontal + rotasi 90°) **hanya untuk split train**.
