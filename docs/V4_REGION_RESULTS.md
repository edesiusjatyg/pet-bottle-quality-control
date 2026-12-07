# Eksperimen area label dan resolusi, dataset v4

## Implementasi

Enam kandidat: crop botol lama, crop botol dengan fallback aman, serta area label
dengan konteks badan. Masing-masing diuji pada input 224 dan 320. CLAHE dimatikan
untuk semua kandidat. Backbone MobileNetV3 dan native projection 960→1280 tetap
frozen. Hanya output 1280→4, sebanyak 5124 parameter, yang dilatih.

`label_context` memakai lebar penuh ROI serta tinggi 12–82% setelah alignment.
Ini crop perkiraan area label beserta badan, bukan detektor label baru atau
segmentasi ground truth. Label tidak diluruskan secara independen. Jika sumbu
botol tidak ditemukan, `guarded_bottle` dan `label_context` memakai foto utuh
agar tidak memperbesar crop yang tidak dapat dipercaya. Kontrol botol lama
dipertahankan agar efek guard dapat dipisahkan dari efek crop area label.

Resep sama: 62 foto train, original + lima augmentasi (372 views), 20 epoch,
batch 16, AdamW, LR 0.001/0.003. Semua varian memakai 5-fold train CV dengan
seed 2026/42/7 dan parent augmentation yang sama. Hyperparameter setiap input
dan pilihan utama ditentukan sebelum fitur validation dibaca.

## Hasil

| Input | LR pilihan CV | Mean train-CV macro-F1 | Validation macro-F1 | Benar validation |
|---|---:|---:|---:|---:|
| Botol lama 224 | 0.003 | 0.7871 | 0.9177 | 43/47 |
| Botol lama 320 | 0.001 | 0.7976 | 0.8550 | 40/47 |
| Botol aman 224 | 0.003 | 0.7699 | 0.8360 | 39/47 |
| Botol aman 320 | 0.001 | 0.8028 | 0.8550 | 40/47 |
| Label + konteks 224 | 0.003 | 0.8014 | 0.8570 | 40/47 |
| Label + konteks 320 | 0.003 | 0.7860 | 0.8339 | 39/47 |

Pilihan algoritme dari train CV adalah `guarded_bottle_320`. Namun, validation
tidak mengonfirmasi peningkatan terhadap kontrol 224. Implementasi ini adalah
eksperimen yang selesai, bukan upgrade performa yang telah terbukti. Tidak ada
deployment aktif atau model produksi yang diganti. Perbedaan antar-input di
tabel juga mencakup pilihan LR dari CV, bukan efek crop/resolusi murni.

Guarded 320 memperbaiki satu kesalahan validation pada `penyok7945.jpg`, tetapi
merusak empat prediksi normal yang sebelumnya benar, yaitu `normal16.JPG`,
`normal7895.jpg`, `normal7897.jpg`, dan `normal8.JPG`. Label-context 224 juga
memperbaiki `penyok7945.jpg`, tetapi merusak empat prediksi lainnya. Semua
perubahan tersedia pada `validation_prediction_changes.csv` dalam paket hasil.

Mean CV sedikit lebih tinggi dengan beberapa varian, tetapi SD antar-fold
masih sekitar 0.09–0.12. Ini variasi skor fold yang saling tumpang tindih,
bukan confidence interval. Gain kecil CV tidak membuktikan generalisasi.

## Analisis kesalahan historis

Analisis berikut memakai hasil model lama native head + CLAHE yang sudah
dievaluasi sebelumnya. Kandidat baru tidak dievaluasi pada test lama.

| Ground truth → prediksi | Jumlah error test model lama |
|---|---:|
| Normal → label miring | 7 |
| Penyok → label miring | 4 |
| Label miring → normal | 1 |
| Normal → penyok | 1 |

1. **Kesalahan input yang terlihat jelas.** Pada `normal01.jpg`, fallback ROI
   lama memilih area dasar botol. Classifier menerima gambar yang tidak
   merepresentasikan seluruh botol. `axis_found=0` merupakan tanda untuk guard,
   tetapi guard pada semua kasus belum meningkatkan skor validation.
2. **Kegagalan pengukuran berbeda dari kegagalan CNN.** Mask label dan sudut
   dapat memilih pantulan atau menghasilkan sudut ekstrem. Nilai tersebut
   merupakan fitur ML. CNN native lama menerima RGB ROI, bukan mask atau nilai
   sudut. Salah mask tidak otomatis menjelaskan salah prediksi CNN.
3. **Input cukup utuh masih bisa salah.** `normal14.JPG` dan `normal6.JPG`
   terlihat utuh setelah crop, tetapi model lama memprediksi label miring.
   Penyebabnya belum dapat dipastikan hanya dari confusion matrix atau mask.
4. **Atribut visual dapat bertumpang tindih.** Foto penyok seperti `penyok01.jpg`
   dan `penyok03.jpg` juga menampilkan label yang berkerut atau tampak miring
   mengikuti deformasi. Ini perlu dibahas dalam aturan kelas dan audit data.
   Label ground truth tidak diubah berdasarkan prediksi atau inspeksi ini.
5. **Hipotesis background belum teruji.** Variasi background/pose terlihat pada
   foto. Ketergantungan kausal model terhadapnya belum dibuktikan. Dibutuhkan
   pasangan foto terkontrol, bukan klaim dari Grad-CAM semata.

## Audit 20 foto pengembangan

Dipilih lima foto per kelas dari anotasi bbox yang sudah ada dan dicocokkan
dengan split v4 saat ini. Hasilnya 13 train dan 7 validation, tanpa test.
Mean bbox IoU adalah 0.7654 tanpa CLAHE dan 0.7849 dengan CLAHE pada subset ini.
Ini penilaian bbox, bukan bukti bahwa semua alignment atau mask label benar.
Tidak tersedia anotasi sudut pada subset ini. Angle MAE tidak dilaporkan.

## Validasi kode dan batasan

- 29 tes lulus tanpa skip, termasuk parity piksel augmentasi dengan kontrol lama,
  pelestarian geometri crop, fallback, serta pemisahan parent train/heldout.
- Kontrol `bottle_224` mereproduksi persis 47 prediksi validation native lama
  dan skor CV-nya. Perbandingan tidak dimulai dari baseline yang berubah diam-diam.
- 282 prediksi validation enam checkpoint cocok setelah pemuatan ulang dan
  penghitungan ulang fitur langsung dari gambar. CLI juga diperiksa pada empat kelas.
- Eksperimen baru tidak membaca gambar test atau memakai skor test untuk seleksi.
  Pembacaan checksum metadata test hanya bagian dari identitas dataset.
- Validation sudah berulang kali diamati dalam pengembangan. Foto dari botol
  fisik baru diperlukan untuk konfirmasi peningkatan yang independen.
- Crop area label dapat membuang petunjuk penyok pada bagian bawah badan.
  Menambah resolusi tidak memperbaiki framing salah atau menambah contoh primer.

## Menjalankan ulang

Dari root repository:

```bash
python progress3_403030/region_experiment.py train \
  --data data/comvis_dataset_v4 --output runs/v4_regions_new \
  --device auto --sizes 224 320 --epochs 20 --augmentation-copies 5 --clahe-edge 0

python progress3_403030/region_experiment.py predict \
  --output progress3_403030/results_v4_regions --image /path/foto.jpg --device cpu
```

Arsip hasil terpisah diekstrak di root repository. Ia berisi checkpoint, cache,
seluruh trial CV, prediksi, confusion matrix, log, dan audit visual. Protokol
pasangan foto dan template pencatatan ada pada `docs/CAPTURE_PAIRS.md` serta
`docs/capture_pairs_template.csv`. Foto baru belum diambil oleh eksperimen ini.
