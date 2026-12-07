# Retraining — v4_split40_30_30_156photos

Dataset: 62 train, 47 validation, 47 test. Test sudah pernah dilihat untuk diagnosis; hasil test berikut bersifat eksploratif dan bukan estimasi peningkatan independen. Label tetap; split dibuat ulang sesuai rasio 40:30:30. Identitas botol fisik belum tersedia.

## Seluruh hasil

| model | split | n | accuracy | macro_f1 |
| --- | --- | --- | --- | --- |
| dl_pcd_frozen_lr001 | test | 47 | 0.8085 | 0.8068 |
| dl_pcd_frozen_lr001 | train | 62 | 1.0000 | 1.0000 |
| dl_pcd_frozen_lr001 | val | 47 | 0.9149 | 0.9188 |
| dl_pcd_frozen_lr003 | test | 47 | 0.8085 | 0.8046 |
| dl_pcd_frozen_lr003 | train | 62 | 1.0000 | 1.0000 |
| dl_pcd_frozen_lr003 | val | 47 | 0.9149 | 0.9177 |
| dl_pcd_partial | test | 47 | 0.8298 | 0.8270 |
| dl_pcd_partial | train | 62 | 1.0000 | 1.0000 |
| dl_pcd_partial | val | 47 | 0.9149 | 0.9185 |
| dl_raw_frozen_lr001 | test | 47 | 0.7234 | 0.7267 |
| dl_raw_frozen_lr001 | train | 62 | 1.0000 | 1.0000 |
| dl_raw_frozen_lr001 | val | 47 | 0.8085 | 0.8125 |
| dl_raw_frozen_lr003 | test | 47 | 0.7447 | 0.7505 |
| dl_raw_frozen_lr003 | train | 62 | 1.0000 | 1.0000 |
| dl_raw_frozen_lr003 | val | 47 | 0.7872 | 0.7884 |
| dl_raw_partial | test | 47 | 0.7447 | 0.7491 |
| dl_raw_partial | train | 62 | 1.0000 | 1.0000 |
| dl_raw_partial | val | 47 | 0.8085 | 0.8125 |
| svm | test | 47 | 0.6170 | 0.6191 |
| svm | train | 62 | 1.0000 | 1.0000 |
| svm | val | 47 | 0.7660 | 0.7747 |
| xgboost | test | 47 | 0.6170 | 0.6315 |
| xgboost | train | 62 | 1.0000 | 1.0000 |
| xgboost | val | 47 | 0.5532 | 0.5707 |

Accuracy dan macro-F1 berbeda. Satu foto test setara 2.13 poin persentase accuracy. Jangan menganggap skor validation sebagai akurasi deployment.

## Preprocessing tersimpan

CLAHE sebelum Canny: clip 0, tile 8×8. Crop mengambil piksel RGB asli. Raw DL tidak menerima CLAHE atau ROI. Konfigurasi yang sama dipakai untuk training, evaluasi, CLI, dan web demo.

## Seleksi DL dari train CV

Strategi pasangan yang dipilih: **frozen_lr003**. Pasangan utama: dl_raw_frozen_lr003, dl_pcd_frozen_lr003.

Pemilihan mengikuti mean macro-F1 TRAIN CV raw/PCD, bukan skor validation atau test. Seluruh strategi tetap disimpan, termasuk partial fine-tuning yang bisa memiliki skor test lebih tinggi. Skor CV adalah kriteria seleksi; ini bukan nested CV.

## Audit semantik train

Proposal ROI: 62/62. Label ditemukan pada foto berlabel: 46/48; sudut tersedia: 44/48. False detection pada kelas label hilang: 2/14. Angka ini adalah coverage pengukuran terhadap kelas yang diketahui, bukan IoU atau MAE geometri.

## Audit semantik val

Proposal ROI: 45/47. Label ditemukan pada foto berlabel: 34/36; sudut tersedia: 31/36. False detection pada kelas label hilang: 5/11. Angka ini adalah coverage pengukuran terhadap kelas yang diketahui, bukan IoU atau MAE geometri.

## ML train-only selection CV

| model | distance | trial | parameters | macro_f1_mean | macro_f1_std | accuracy_mean | accuracy_std |
| --- | --- | --- | --- | --- | --- | --- | --- |
| svm | 1 | 0 | {"C": 1.0, "kernel": "linear"} | 0.5201 | 0.0912 | 0.5474 | 0.0978 |
| svm | 1 | 1 | {"C": 0.1, "gamma": "scale", "kernel": "rbf"} | 0.2208 | 0.1227 | 0.3385 | 0.1009 |
| svm | 1 | 2 | {"C": 1.0, "gamma": "scale", "kernel": "rbf"} | 0.4664 | 0.0865 | 0.4667 | 0.0988 |
| svm | 1 | 3 | {"C": 10.0, "gamma": "scale", "kernel": "rbf"} | 0.4754 | 0.1385 | 0.4795 | 0.1533 |
| xgboost | 1 | 0 | {"learning_rate": 0.05, "max_depth": 1, "n_estimators": 120} | 0.6296 | 0.1878 | 0.6308 | 0.1865 |
| xgboost | 1 | 1 | {"learning_rate": 0.05, "max_depth": 2, "n_estimators": 120} | 0.6311 | 0.1838 | 0.6295 | 0.1868 |
| svm | 2 | 0 | {"C": 1.0, "kernel": "linear"} | 0.5652 | 0.1533 | 0.5795 | 0.1613 |
| svm | 2 | 1 | {"C": 0.1, "gamma": "scale", "kernel": "rbf"} | 0.2355 | 0.1287 | 0.3551 | 0.1066 |
| svm | 2 | 2 | {"C": 1.0, "gamma": "scale", "kernel": "rbf"} | 0.4682 | 0.0336 | 0.4821 | 0.0617 |
| svm | 2 | 3 | {"C": 10.0, "gamma": "scale", "kernel": "rbf"} | 0.4754 | 0.1385 | 0.4795 | 0.1533 |
| xgboost | 2 | 0 | {"learning_rate": 0.05, "max_depth": 1, "n_estimators": 120} | 0.5956 | 0.1174 | 0.5974 | 0.1079 |
| xgboost | 2 | 1 | {"learning_rate": 0.05, "max_depth": 2, "n_estimators": 120} | 0.5827 | 0.1294 | 0.5962 | 0.1250 |
| svm | 4 | 0 | {"C": 1.0, "kernel": "linear"} | 0.4827 | 0.1187 | 0.5154 | 0.1315 |
| svm | 4 | 1 | {"C": 0.1, "gamma": "scale", "kernel": "rbf"} | 0.2363 | 0.1265 | 0.3551 | 0.1066 |
| svm | 4 | 2 | {"C": 1.0, "gamma": "scale", "kernel": "rbf"} | 0.4977 | 0.0766 | 0.4974 | 0.0846 |
| svm | 4 | 3 | {"C": 10.0, "gamma": "scale", "kernel": "rbf"} | 0.5296 | 0.1393 | 0.5282 | 0.1483 |
| xgboost | 4 | 0 | {"learning_rate": 0.05, "max_depth": 1, "n_estimators": 120} | 0.5614 | 0.1230 | 0.5641 | 0.1220 |
| xgboost | 4 | 1 | {"learning_rate": 0.05, "max_depth": 2, "n_estimators": 120} | 0.5537 | 0.1322 | 0.5603 | 0.1487 |


## DL train-only selection CV

| strategy | branch | macro_f1_mean | macro_f1_std | accuracy_mean | accuracy_std |
| --- | --- | --- | --- | --- | --- |
| frozen_lr001 | raw | 0.8288 | 0.0270 | 0.8230 | 0.0234 |
| frozen_lr003 | raw | 0.8453 | 0.0550 | 0.8397 | 0.0522 |
| partial | raw | 0.8127 | 0.0072 | 0.8063 | 0.0055 |
| frozen_lr001 | pcd | 0.7033 | 0.0409 | 0.6937 | 0.0244 |
| frozen_lr003 | pcd | 0.6999 | 0.0386 | 0.6937 | 0.0244 |
| partial | pcd | 0.7309 | 0.0344 | 0.7254 | 0.0324 |


## Perubahan yang benar-benar dijalankan

- ROI cap-anchored dari citra saja, rotasi saat sumbu ditemukan, tinggi kanonik 512; fallback dan kegagalan tetap ditandai.
- Deteksi kertas label dibatasi outline botol dan didukung tinta dengan kontras lokal; pantulan background berwarna tidak otomatis dianggap tinta.
- Profil lebar dinormalisasi tinggi botol. Normal reference, imputer, scaler dipasang ulang di setiap fold train.
- GLCM d dipilih per model dari kandidat CLI melalui train-only CV. Jumlah fold dan hyperparameter ada pada search plan.
- DL head 20 epoch; partial kemudian melatih 2 block terakhir 8 epoch. BN running statistics dibekukan; perubahan tensor backbone diverifikasi.
- Augmentasi brightness/contrast, rotasi/translasi kecil, Gaussian noise dan blur ringan hanya pada parent TRAIN fold. 5 view tambahan per foto, total 372 views dari 62 foto primer. Validation/test tetap original. Tidak ada deformasi elastis atau rotasi label terpisah.

## Pemeriksaan kualitas dan keterbatasan

Lihat `verification.json` untuk kesetaraan seluruh prediksi validation setelah reload dan audit pemisahan parent CV. Lihat `backbone_update_*_final.json` untuk bukti bobot backbone berubah dan BN running statistics tidak berubah. Lihat `vision_audit/` untuk proposal ROI dan overlay mask label. Proposal ditemukan tidak sama dengan bounding box benar menurut anotasi manusia.

Pengukuran sudut sekarang tersedia, tetapi MAE sudut dan IoU ROI terhadap anotasi manual belum diukur. `manual_geometry_annotations_template.csv` dan `evaluate_annotations.py` disediakan untuk evaluasi itu; tidak ada ground truth geometri yang direkayasa. Heuristik ini bergantung pada cap biru dan karakter label Aquviva; botol atau desain lain perlu divalidasi ulang.

Grad-CAM berada di `importance/`; peta ini beresolusi rendah dan tidak membuktikan ketergantungan kausal pada background. Permutation importance hanya pada 47 validation dan sensitif terhadap korelasi fitur. Pengumpulan botol independen dan kondisi pengambilan yang seimbang masih diperlukan; kode tidak dapat menciptakan sampel primer baru.

