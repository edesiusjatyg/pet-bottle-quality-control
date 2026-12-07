# Retraining v4, 7 Desember 2026

156 foto primer, split 62 train, 47 validation, 47 test. Dataset dan split berasal
dari commit `01c948d`, branch `feat/clahe-roi-and-web-demo`. Seluruh checksum gambar
dan pembagian dataset berhasil diaudit. Tidak ada perubahan label atau split.

## Eksperimen yang dijalankan

Dua run lengkap, baseline CLAHE off dan CLAHE-before-Canny clip 2, tile 8×8.
CLAHE hanya membantu lokalisasi ROI. Crop tetap berasal dari piksel RGB asli.
Raw DL tidak menggunakan CLAHE maupun ROI. Tidak ada CLAHE tambahan pada crop
atau cap HSV masking.

Parameter sama pada kedua run: seed 2026, ukuran input DL 224, batch 16,
ML CV 5-fold, DL CV 3-fold, GLCM d 1/2/4, head 20 epoch, partial fine-tuning
dua block terakhir 8 epoch. ML memakai 62 foto original. DL memakai original
dan lima augmentasi per foto, total 372 views dari 62 parent train.
Validation dan test hanya memakai original. Seluruh augmentasi satu parent
tetap berada di training fold yang sama.

Eksekusi menggunakan CPU, PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu,
scikit-learn 1.8.0, XGBoost 2.1.4. Versi lengkap dan waktu tiap run tercatat
pada `environment_all.json` dan `status_all.json` di arsip hasil.

## Perbandingan validation pada model yang sepadan

| Model | Baseline macro-F1 | CLAHE macro-F1 |
|---|---:|---:|
| SVM, konfigurasi dipilih train CV masing-masing | 0.7747 | 0.5648 |
| XGBoost, konfigurasi dipilih train CV masing-masing | 0.5707 | 0.6017 |
| Raw DL frozen LR 0.001 | 0.8125 | 0.8125 |
| PCD DL frozen LR 0.001 | 0.9188 | 0.9395 |
| Raw DL partial | 0.8125 | 0.8125 |
| PCD DL partial | 0.9185 | 0.9173 |

CLAHE memberikan efek bercampur. Kenaikan ROI IoU dari eksperimen lama tidak
menjamin semua classifier membaik. Pembanding Raw dengan strategi sama identik.
Perbandingan SVM/XGBoost juga mencakup perubahan hyperparameter/GLCM hasil CV.

## Pasangan DL yang dipilih dari train CV

| Run | Strategi pasangan | Mean macro-F1 train CV Raw/PCD |
|---|---|---:|
| Baseline | frozen_lr003 | 0.7726 |
| CLAHE | frozen_lr001 | 0.7968 |

Pada run CLAHE, alternatif frozen_lr003 memperoleh 0.7893, partial 0.7891.
Pemilihan pasangan sudah selesai sebelum evaluasi test. Backend kini mengikuti
`selected_models`, sehingga run baru menampilkan frozen_lr001, bukan selalu partial.

## Test run CLAHE yang sudah dikunci

| Model yang ditampilkan demo | Accuracy | Macro-F1 |
|---|---:|---:|
| SVM | 0.6170 | 0.6300 |
| XGBoost | 0.6809 | 0.6842 |
| Raw DL frozen_lr001 | 0.7234 | 0.7267 |
| PCD DL frozen_lr001 | 0.7872 | 0.7941 |

Test dievaluasi sekali setelah konfigurasi dikunci, tanpa tuning lanjutan.
Untuk transparansi, evaluator juga menyimpan skor kandidat yang tidak dipilih.
PCD partial memiliki macro-F1 test 0.8481. Skor ini tidak menggantikan keputusan
CV. Baseline tidak dievaluasi pada test, sehingga tabel ini tidak mengukur
peningkatan test terhadap baseline.

Test v4 adalah resplit yang mencakup foto dari pengembangan sebelumnya.
Hasil bersifat eksploratif. Identitas botol fisik belum diketahui. Selisih
validation dan test tidak boleh dibaca sebagai akurasi deployment.

## Validasi implementasi

- 24 unit/regression tests lulus, tanpa skip, menggunakan dataset v4.
- Masing-masing run memverifikasi 376 prediksi validation setelah reload,
  mencakup 8 checkpoint classifier dan 47 foto.
- 188 prediksi upload HTTP cocok dengan CLI dan prediksi validation tersimpan
  untuk empat model demo, termasuk skor softmax DL dalam toleransi 1e-7.
- Model legacy tanpa field preprocessing tetap dapat dimuat, dan satu upload
  HTTP dicocokkan dengan CLI.
- Paket deployment memakai checkpoint pilihan dari config, mencakup backbone
  frozen yang dibutuhkan. Checksum paket dan HTTP inference diuji di proses
  terpisah yang hanya memakai source dan model di dalam paket.

Arsip hasil terpisah memuat kedua run, checkpoint, laporan aktual, prediksi per
foto, confusion matrix, Grad-CAM validation, konfigurasi, lineage augmentasi,
log, serta receipt penguncian dan evaluasi test. Ekstrak ke root repository.
Tidak ada deployment aktif yang diganti. Gunakan perintah pada README untuk
menjalankan backend lokal atau membuat paket Docker Space baru.
