# Progress3 v3.3 — split 40:30:30 dan augmentasi

Eksperimen lanjutan pada pembagian ulang foto yang sama (40 train, 31 validation, 31 test). Test sudah pernah dilihat untuk diagnosis; hasil test berikut bersifat eksploratif dan bukan estimasi peningkatan independen. Tidak ada perubahan label atau split. Identitas botol fisik belum tersedia.

## Seluruh hasil

| model | split | n | accuracy | macro_f1 |
| --- | --- | --- | --- | --- |
| dl_pcd_frozen_lr001 | test | 31 | 0.7419 | 0.7333 |
| dl_pcd_frozen_lr001 | train | 40 | 1.0000 | 1.0000 |
| dl_pcd_frozen_lr001 | val | 31 | 0.7097 | 0.7077 |
| dl_pcd_frozen_lr003 | test | 31 | 0.7742 | 0.7750 |
| dl_pcd_frozen_lr003 | train | 40 | 1.0000 | 1.0000 |
| dl_pcd_frozen_lr003 | val | 31 | 0.7419 | 0.7375 |
| dl_pcd_partial | test | 31 | 0.7742 | 0.7750 |
| dl_pcd_partial | train | 40 | 1.0000 | 1.0000 |
| dl_pcd_partial | val | 31 | 0.7419 | 0.7375 |
| dl_raw_frozen_lr001 | test | 31 | 0.7419 | 0.7462 |
| dl_raw_frozen_lr001 | train | 40 | 1.0000 | 1.0000 |
| dl_raw_frozen_lr001 | val | 31 | 0.8710 | 0.8702 |
| dl_raw_frozen_lr003 | test | 31 | 0.8065 | 0.8150 |
| dl_raw_frozen_lr003 | train | 40 | 1.0000 | 1.0000 |
| dl_raw_frozen_lr003 | val | 31 | 0.8387 | 0.8421 |
| dl_raw_partial | test | 31 | 0.7742 | 0.7820 |
| dl_raw_partial | train | 40 | 1.0000 | 1.0000 |
| dl_raw_partial | val | 31 | 0.8387 | 0.8375 |
| svm | test | 31 | 0.5484 | 0.5571 |
| svm | train | 40 | 1.0000 | 1.0000 |
| svm | val | 31 | 0.4516 | 0.4416 |
| xgboost | test | 31 | 0.5806 | 0.5675 |
| xgboost | train | 40 | 0.9750 | 0.9749 |
| xgboost | val | 31 | 0.5806 | 0.5611 |

Accuracy dan macro-F1 berbeda. Satu foto test setara 3.23 poin persentase accuracy. Jangan menganggap skor validation sebagai akurasi deployment.

## Seleksi DL dari train CV

Strategi pasangan yang dipilih: **partial**. Pasangan utama: dl_raw_partial, dl_pcd_partial.

Pemilihan mengikuti mean macro-F1 TRAIN CV raw/PCD, bukan skor validation atau test. Seluruh strategi tetap disimpan, termasuk partial fine-tuning yang bisa memiliki skor test lebih tinggi. Skor CV adalah kriteria seleksi; ini bukan nested CV.

## Audit semantik train

Proposal ROI: 40/40. Label ditemukan pada foto berlabel: 29/31; sudut tersedia: 27/31. False detection pada kelas label hilang: 0/9. Angka ini adalah coverage pengukuran terhadap kelas yang diketahui, bukan IoU atau MAE geometri.

## Audit semantik val

Proposal ROI: 30/31. Label ditemukan pada foto berlabel: 20/23; sudut tersedia: 19/23. False detection pada kelas label hilang: 0/8. Angka ini adalah coverage pengukuran terhadap kelas yang diketahui, bukan IoU atau MAE geometri.

## ML train-only selection CV

| model | distance | trial | parameters | macro_f1_mean | macro_f1_std | accuracy_mean | accuracy_std |
| --- | --- | --- | --- | --- | --- | --- | --- |
| svm | 1 | 0 | {"C": 1.0, "kernel": "linear"} | 0.4300 | 0.1456 | 0.4500 | 0.1118 |
| svm | 1 | 1 | {"C": 0.1, "gamma": "scale", "kernel": "rbf"} | 0.1085 | 0.0420 | 0.1500 | 0.0559 |
| svm | 1 | 2 | {"C": 1.0, "gamma": "scale", "kernel": "rbf"} | 0.3943 | 0.0592 | 0.4000 | 0.0559 |
| svm | 1 | 3 | {"C": 10.0, "gamma": "scale", "kernel": "rbf"} | 0.4700 | 0.1750 | 0.4750 | 0.1630 |
| xgboost | 1 | 0 | {"learning_rate": 0.05, "max_depth": 1, "n_estimators": 120} | 0.4517 | 0.1465 | 0.4500 | 0.1425 |
| xgboost | 1 | 1 | {"learning_rate": 0.05, "max_depth": 2, "n_estimators": 120} | 0.4433 | 0.0573 | 0.4500 | 0.0685 |
| svm | 2 | 0 | {"C": 1.0, "kernel": "linear"} | 0.4433 | 0.1747 | 0.4750 | 0.1630 |
| svm | 2 | 1 | {"C": 0.1, "gamma": "scale", "kernel": "rbf"} | 0.2092 | 0.1388 | 0.2750 | 0.1630 |
| svm | 2 | 2 | {"C": 1.0, "gamma": "scale", "kernel": "rbf"} | 0.4094 | 0.1027 | 0.4250 | 0.1425 |
| svm | 2 | 3 | {"C": 10.0, "gamma": "scale", "kernel": "rbf"} | 0.5000 | 0.1550 | 0.5000 | 0.1531 |
| xgboost | 2 | 0 | {"learning_rate": 0.05, "max_depth": 1, "n_estimators": 120} | 0.5133 | 0.1828 | 0.5250 | 0.1854 |
| xgboost | 2 | 1 | {"learning_rate": 0.05, "max_depth": 2, "n_estimators": 120} | 0.4250 | 0.1140 | 0.4500 | 0.1425 |
| svm | 4 | 0 | {"C": 1.0, "kernel": "linear"} | 0.4417 | 0.1466 | 0.4500 | 0.1118 |
| svm | 4 | 1 | {"C": 0.1, "gamma": "scale", "kernel": "rbf"} | 0.2092 | 0.1388 | 0.2750 | 0.1630 |
| svm | 4 | 2 | {"C": 1.0, "gamma": "scale", "kernel": "rbf"} | 0.4295 | 0.0858 | 0.4500 | 0.1118 |
| svm | 4 | 3 | {"C": 10.0, "gamma": "scale", "kernel": "rbf"} | 0.4833 | 0.1518 | 0.4750 | 0.1369 |
| xgboost | 4 | 0 | {"learning_rate": 0.05, "max_depth": 1, "n_estimators": 120} | 0.4402 | 0.1247 | 0.4250 | 0.1118 |
| xgboost | 4 | 1 | {"learning_rate": 0.05, "max_depth": 2, "n_estimators": 120} | 0.3952 | 0.0989 | 0.4000 | 0.1046 |


## DL train-only selection CV

| strategy | branch | macro_f1_mean | macro_f1_std | accuracy_mean | accuracy_std |
| --- | --- | --- | --- | --- | --- |
| frozen_lr001 | raw | 0.6071 | 0.1392 | 0.6282 | 0.1110 |
| frozen_lr003 | raw | 0.6816 | 0.0103 | 0.6758 | 0.0286 |
| partial | raw | 0.7018 | 0.0274 | 0.6996 | 0.0127 |
| frozen_lr001 | pcd | 0.6282 | 0.1113 | 0.6282 | 0.1110 |
| frozen_lr003 | pcd | 0.6780 | 0.0921 | 0.6777 | 0.0997 |
| partial | pcd | 0.7294 | 0.0509 | 0.7271 | 0.0730 |


## Perubahan yang benar-benar dijalankan

- ROI cap-anchored dari citra saja, rotasi saat sumbu ditemukan, tinggi kanonik 512; fallback dan kegagalan tetap ditandai.
- Deteksi kertas label dibatasi outline botol dan didukung tinta dengan kontras lokal; pantulan background berwarna tidak otomatis dianggap tinta.
- Profil lebar dinormalisasi tinggi botol. Normal reference, imputer, scaler dipasang ulang di setiap fold train.
- GLCM d dipilih per model dari kandidat CLI. ML menggunakan 5-fold; DL default 3-fold karena biaya fine-tuning.
- DL melatih head 20 epoch; partial kemudian melatih 2 block terakhir 8 epoch. BN running statistics dibekukan; perubahan tensor backbone diverifikasi.
- Augmentasi brightness/contrast, rotasi/translasi kecil, Gaussian noise dan blur ringan hanya pada parent TRAIN fold. Default 5 view tambahan per foto, total 240 views dari 40 foto primer. Validation/test tetap original. Tidak ada deformasi elastis atau rotasi label terpisah.

## Pemeriksaan kualitas dan keterbatasan

Lihat `verification.json` untuk kesetaraan seluruh prediksi validation setelah reload dan audit pemisahan parent CV. Lihat `backbone_update_*_final.json` untuk bukti bobot backbone berubah dan BN running statistics tidak berubah. Lihat `vision_audit/` untuk proposal ROI dan overlay mask label. Proposal ditemukan tidak sama dengan bounding box benar menurut anotasi manusia.

Pengukuran sudut sekarang tersedia, tetapi MAE sudut dan IoU ROI terhadap anotasi manual belum diukur. `manual_geometry_annotations_template.csv` dan `evaluate_annotations.py` disediakan untuk evaluasi itu; tidak ada ground truth geometri yang direkayasa. Heuristik ini bergantung pada cap biru dan karakter label Aquviva; botol atau desain lain perlu divalidasi ulang.

Grad-CAM berada di `importance/`; peta ini beresolusi rendah dan tidak membuktikan ketergantungan kausal pada background. Permutation importance hanya pada 31 validation dan sensitif terhadap korelasi fitur. Pengumpulan botol independen dan kondisi pengambilan yang seimbang masih diperlukan; kode tidak dapat menciptakan sampel primer baru.

