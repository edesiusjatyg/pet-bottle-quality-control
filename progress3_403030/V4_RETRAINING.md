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

Tabel awal ini memakai pipeline utama `run.py`, yaitu head linear 960→4 atau
partial fine-tuning. Arsitektur ini berbeda dari native head pada headline PPT 3.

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

## Pembanding native head sesuai PPT 3

PPT 3 memakai frozen MobileNetV3 → GAP 960 → frozen pretrained projection
960→1280 + Hardswish → dropout → output 4 kelas. Karena itu dijalankan dua
eksperimen tambahan melalui `head_comparison.py`, masing-masing dengan dan
tanpa CLAHE. Setiap eksperimen membandingkan linear, native, dan RBF-SVM dengan
matched 5-fold × seed 2026/42/7, augmentation parent sama, 20 epoch, batch 16.

Train CV memilih family native pada kedua run. Mean CV pasangan Raw/PCD adalah
0.8052 pada baseline dan 0.8073 pada CLAHE. Namun, LR hasil seleksinya berbeda,
0.003 untuk baseline dan 0.001 untuk CLAHE. Karena itu ada kontrol tambahan
dengan learning rate tetap untuk mengisolasi efek CLAHE.

| Native PCD, LR tetap | Baseline CV macro-F1 | CLAHE CV macro-F1 | Baseline validation macro-F1 | CLAHE validation macro-F1 |
|---|---:|---:|---:|---:|
| 0.001 | 0.7709 | 0.7902 | 0.8985 | 0.9395 |
| 0.003, setelan lama PPT | 0.7871 | 0.7902 | 0.9177 | 0.9189 |

Pada LR 0.003, accuracy validation tetap 43/47 pada kedua konfigurasi. Pada LR
0.001, accuracy naik dari 42/47 menjadi 44/47. Native Raw memiliki macro-F1
validation 0.7626 yang sama pada keempat kontrol. Tabel ini memakai 47 foto
validation v4, bukan 31 foto test pada PPT 3. Jangan membandingkan skor kedua
dataset secara langsung sebagai bukti peningkatan.

Kesimpulan CLAHE: manfaat bergantung pada classifier dan hyperparameter.
Native PCD LR 0.001 memperoleh manfaat, sedangkan native LR lama 0.003 hampir
tidak berubah. SVM handcrafted menurun dan XGBoost naik sedikit. CLAHE layak
dipertahankan sebagai kandidat/ablation, tanpa klaim memperbaiki semua model.

Pembanding tersimpan pada `results_v4_heads_baseline/`,
`results_v4_heads_clahe/`, dan `results_v4_native_ablation/` dalam arsip.
Script `tools/native_clahe_ablation.py` mereproduksi kontrol LR tetap dari cache
yang terverifikasi. Kedua run head comparison telah memverifikasi 282 prediksi
validation setelah reload dan kesetaraan image-vs-embedding. Tambahan eksperimen
native tidak otomatis mengganti pasangan DL dari `run.py` pada demo.

Setelah semua model dan kontrol selesai dilatih, baseline dan CLAHE dikunci,
lalu masing-masing dievaluasi sekali pada test v4 yang sama. Tidak ada refit
atau perubahan seleksi berdasarkan test. Kontrol LR tetap menggunakan checkpoint
yang sudah dilatih sebelumnya melalui `tools/evaluate_native_controls.py`.

| Native PCD, LR tetap | Baseline test macro-F1 | CLAHE test macro-F1 | Baseline test accuracy | CLAHE test accuracy |
|---|---:|---:|---:|---:|
| 0.001 | 0.7237 | 0.7276 | 34/47 | 34/47 |
| 0.003, setelan lama PPT | 0.7706 | 0.7445 | 36/47 | 35/47 |

Gain validation tidak bertahan secara konsisten pada test. Pada LR lama 0.003,
CLAHE menurunkan test macro-F1. Pada LR 0.001, selisih test macro-F1 hanya 0.0039
dan accuracy sama. Kesimpulan final adalah CLAHE tidak konsisten meningkatkan
generalisasi. Seluruh perbandingan test tetap eksploratif karena resplit dan
riwayat pemakaian foto, bukan estimasi generalisasi yang independen.

## Test run CLAHE utama yang sudah dikunci

| Model yang ditampilkan demo | Accuracy | Macro-F1 |
|---|---:|---:|
| SVM | 0.6170 | 0.6300 |
| XGBoost | 0.6809 | 0.6842 |
| Raw DL frozen_lr001 | 0.7234 | 0.7267 |
| PCD DL frozen_lr001 | 0.7872 | 0.7941 |

Test dievaluasi sekali setelah konfigurasi dikunci, tanpa tuning lanjutan.
Untuk transparansi, evaluator juga menyimpan skor kandidat yang tidak dipilih.
PCD partial memiliki macro-F1 test 0.8481. Skor ini tidak menggantikan keputusan
CV. Evaluasi tambahan baseline kemudian dijalankan pada split test yang sama,
tanpa mengubah konfigurasi. Perbandingan test model utama:

| Model, konfigurasi terpilih per run | Baseline macro-F1 | CLAHE macro-F1 |
|---|---:|---:|
| SVM | 0.6191 | 0.6300 |
| XGBoost | 0.6315 | 0.6842 |
| PCD DL frozen, strategi CV masing-masing | 0.8046 | 0.7941 |
| PCD DL partial, konfigurasi sama | 0.8270 | 0.8481 |

Perbandingan strategi hasil seleksi juga mencakup perbedaan hyperparameter.
Kontrol frozen linear pada LR 0.001 yang sama menghasilkan 0.8068 tanpa CLAHE
dan 0.7941 dengan CLAHE. Tidak ada penetapan ulang model dari skor test.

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
