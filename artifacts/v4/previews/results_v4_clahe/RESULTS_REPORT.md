# Retraining — v4_split40_30_30_156photos

Dataset: 62 train, 47 validation, 47 test. Test sudah pernah dilihat untuk diagnosis; hasil test berikut bersifat eksploratif dan bukan estimasi peningkatan independen. Label tetap; split dibuat ulang sesuai rasio 40:30:30. Identitas botol fisik belum tersedia.

## Seluruh hasil

| model | split | n | accuracy | macro_f1 |
| --- | --- | --- | --- | --- |
| dl_pcd_frozen_lr001 | test | 47 | 0.7872 | 0.7941 |
| dl_pcd_frozen_lr001 | train | 62 | 0.9839 | 0.9842 |
| dl_pcd_frozen_lr001 | val | 47 | 0.9362 | 0.9395 |
| dl_pcd_frozen_lr003 | test | 47 | 0.7872 | 0.7875 |
| dl_pcd_frozen_lr003 | train | 62 | 1.0000 | 1.0000 |
| dl_pcd_frozen_lr003 | val | 47 | 0.9149 | 0.9189 |
| dl_pcd_partial | test | 47 | 0.8511 | 0.8481 |
| dl_pcd_partial | train | 62 | 1.0000 | 1.0000 |
| dl_pcd_partial | val | 47 | 0.9149 | 0.9173 |
| dl_raw_frozen_lr001 | test | 47 | 0.7234 | 0.7267 |
| dl_raw_frozen_lr001 | train | 62 | 1.0000 | 1.0000 |
| dl_raw_frozen_lr001 | val | 47 | 0.8085 | 0.8125 |
| dl_raw_frozen_lr003 | test | 47 | 0.7447 | 0.7505 |
| dl_raw_frozen_lr003 | train | 62 | 1.0000 | 1.0000 |
| dl_raw_frozen_lr003 | val | 47 | 0.7872 | 0.7884 |
| dl_raw_partial | test | 47 | 0.7447 | 0.7491 |
| dl_raw_partial | train | 62 | 1.0000 | 1.0000 |
| dl_raw_partial | val | 47 | 0.8085 | 0.8125 |
| svm | test | 47 | 0.6170 | 0.6300 |
| svm | train | 62 | 1.0000 | 1.0000 |
| svm | val | 47 | 0.5532 | 0.5648 |
| xgboost | test | 47 | 0.6809 | 0.6842 |
| xgboost | train | 62 | 0.9355 | 0.9359 |
| xgboost | val | 47 | 0.5957 | 0.6017 |

Accuracy dan macro-F1 berbeda. Satu foto test setara 2.13 poin persentase accuracy. Jangan menganggap skor validation sebagai akurasi deployment.

## Preprocessing tersimpan

CLAHE sebelum Canny: clip 2, tile 8×8. Crop mengambil piksel RGB asli. Raw DL tidak menerima CLAHE atau ROI. Konfigurasi yang sama dipakai untuk training, evaluasi, CLI, dan web demo.

## Seleksi DL dari train CV

Strategi pasangan yang dipilih: **frozen_lr001**. Pasangan utama: dl_raw_frozen_lr001, dl_pcd_frozen_lr001.

Pemilihan mengikuti mean macro-F1 TRAIN CV raw/PCD, bukan skor validation atau test. Seluruh strategi tetap disimpan, termasuk partial fine-tuning yang bisa memiliki skor test lebih tinggi. Skor CV adalah kriteria seleksi; ini bukan nested CV.

## Audit semantik train

Proposal ROI: 62/62. Label ditemukan pada foto berlabel: 47/48; sudut tersedia: 42/48. False detection pada kelas label hilang: 3/14. Angka ini adalah coverage pengukuran terhadap kelas yang diketahui, bukan IoU atau MAE geometri.

## Audit semantik val

Proposal ROI: 45/47. Label ditemukan pada foto berlabel: 31/36; sudut tersedia: 29/36. False detection pada kelas label hilang: 7/11. Angka ini adalah coverage pengukuran terhadap kelas yang diketahui, bukan IoU atau MAE geometri.

## ML train-only selection CV

| model | distance | trial | parameters | macro_f1_mean | macro_f1_std | accuracy_mean | accuracy_std |
| --- | --- | --- | --- | --- | --- | --- | --- |
| svm | 1 | 0 | {"C": 1.0, "kernel": "linear"} | 0.6925 | 0.1288 | 0.6910 | 0.1271 |
| svm | 1 | 1 | {"C": 0.1, "gamma": "scale", "kernel": "rbf"} | 0.2515 | 0.1033 | 0.3564 | 0.0978 |
| svm | 1 | 2 | {"C": 1.0, "gamma": "scale", "kernel": "rbf"} | 0.6207 | 0.1050 | 0.6295 | 0.1060 |
| svm | 1 | 3 | {"C": 10.0, "gamma": "scale", "kernel": "rbf"} | 0.6605 | 0.0929 | 0.6603 | 0.0946 |
| xgboost | 1 | 0 | {"learning_rate": 0.05, "max_depth": 1, "n_estimators": 120} | 0.4843 | 0.1215 | 0.4821 | 0.0853 |
| xgboost | 1 | 1 | {"learning_rate": 0.05, "max_depth": 2, "n_estimators": 120} | 0.4667 | 0.1220 | 0.4641 | 0.1264 |
| svm | 2 | 0 | {"C": 1.0, "kernel": "linear"} | 0.6756 | 0.1394 | 0.6744 | 0.1362 |
| svm | 2 | 1 | {"C": 0.1, "gamma": "scale", "kernel": "rbf"} | 0.2519 | 0.1037 | 0.3564 | 0.0978 |
| svm | 2 | 2 | {"C": 1.0, "gamma": "scale", "kernel": "rbf"} | 0.6380 | 0.0854 | 0.6462 | 0.0850 |
| svm | 2 | 3 | {"C": 10.0, "gamma": "scale", "kernel": "rbf"} | 0.6421 | 0.0848 | 0.6436 | 0.0813 |
| xgboost | 2 | 0 | {"learning_rate": 0.05, "max_depth": 1, "n_estimators": 120} | 0.4705 | 0.1676 | 0.4628 | 0.1643 |
| xgboost | 2 | 1 | {"learning_rate": 0.05, "max_depth": 2, "n_estimators": 120} | 0.4689 | 0.1133 | 0.4641 | 0.1264 |
| svm | 4 | 0 | {"C": 1.0, "kernel": "linear"} | 0.6581 | 0.1146 | 0.6590 | 0.1146 |
| svm | 4 | 1 | {"C": 0.1, "gamma": "scale", "kernel": "rbf"} | 0.2519 | 0.1037 | 0.3564 | 0.0978 |
| svm | 4 | 2 | {"C": 1.0, "gamma": "scale", "kernel": "rbf"} | 0.6380 | 0.0854 | 0.6462 | 0.0850 |
| svm | 4 | 3 | {"C": 10.0, "gamma": "scale", "kernel": "rbf"} | 0.6281 | 0.0808 | 0.6282 | 0.0769 |
| xgboost | 4 | 0 | {"learning_rate": 0.05, "max_depth": 1, "n_estimators": 120} | 0.4834 | 0.1323 | 0.4641 | 0.1357 |
| xgboost | 4 | 1 | {"learning_rate": 0.05, "max_depth": 2, "n_estimators": 120} | 0.4583 | 0.0748 | 0.4500 | 0.0793 |


## DL train-only selection CV

| strategy | branch | macro_f1_mean | macro_f1_std | accuracy_mean | accuracy_std |
| --- | --- | --- | --- | --- | --- |
| frozen_lr001 | raw | 0.8288 | 0.0270 | 0.8230 | 0.0234 |
| frozen_lr003 | raw | 0.8453 | 0.0550 | 0.8397 | 0.0522 |
| partial | raw | 0.8127 | 0.0072 | 0.8063 | 0.0055 |
| frozen_lr001 | pcd | 0.7648 | 0.0101 | 0.7579 | 0.0069 |
| frozen_lr003 | pcd | 0.7334 | 0.0185 | 0.7254 | 0.0324 |
| partial | pcd | 0.7656 | 0.0105 | 0.7579 | 0.0069 |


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

