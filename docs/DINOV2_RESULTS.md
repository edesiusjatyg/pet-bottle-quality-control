# DINOv2 frozen features, 7 Desember 2026

Kode: `progress3_403030/dino_frozen.py`. Hasil: `progress3_403030/results_v4_dino_v2s/`.
Backbone `facebook/dinov2-small` (ViT-S/14, 22 juta parameter, Apache-2.0), dibekukan.
Dijalankan dari branch `feat/dino-frozen` (turunan `codex/v4-label-context`).

## Protokol

Sama dengan `head_comparison.py`: dataset v4 (62 train, 47 val, 47 test), augmentasi
lima salinan per parent dengan seed 2026, CV 5-fold x seed 2026/42/7 hanya pada train,
macro-F1, seluruh augmentasi satu parent berada pada fold yang sama. Input 224 (16 x 14),
letterbox, normalisasi ImageNet. Dua cabang: **raw** (foto utuh) dan **pcd** (ROI lama,
CLAHE off). Fitur diekstrak dengan `eval()` dan `inference_mode()` di CPU dan di-cache
dengan identitas dataset, SHA-256 weights, preprocessing dan SHA kode.
Konfigurasi utama dideklarasikan sebelum menjalankan: **class token + logistic
regression**. Class+mean-patch dan RBF-SVM adalah ablation. Hyperparameter dipilih dari
train CV (rata-rata raw+pcd). Modul training tetap menolak `test`. Evaluasi final kini dilakukan terpisah melalui `dino_test.py`, setelah konfigurasi dikunci, tanpa refit atau seleksi ulang.

## Hasil

| Model | CV train raw+pcd (rata-rata) | Val macro-F1 raw | Val macro-F1 pcd |
|---|---:|---:|---:|
| **cls + LogReg (utama)** | **0.887** | 0.841 | 0.959 |
| cls + SVM | 0.873 | 0.880 | 0.959 |
| cls+mean + LogReg | 0.878 | 0.836 | 0.959 |
| cls+mean + SVM | 0.836 | 0.900 | 0.959 |
| MobileNetV3 native head (baseline CLAHE off, LR 0.003) | 0.787 (PCD) | 0.763 | 0.918 |

Konfigurasi utama: raw 39/47 benar, pcd 45/47. Dibanding native head MobileNet pada
val yang sama: raw memperbaiki 7 foto dan merusak 4, pcd memperbaiki 3 dan merusak 1.
Kesalahan pcd: `labelmiring7918.jpg` (jadi normal) dan `penyok04.jpg` (jadi label_miring).
Kesalahan raw terkonsentrasi pada normal <-> label_miring (6 foto). Pola ini sama
dengan MobileNet: label miring dan normal paling sulit dipisah tanpa ROI.

Verifikasi parity (`verify.json`): fitur satu-per-satu cocok dengan cache batch
(selisih maksimum 3.4e-05) dan 8 model yang dimuat ulang menghasilkan prediksi
validation yang identik dengan yang tersimpan (0 mismatch).

## Batasan

- Val hanya 47 foto: satu foto sama dengan 2.1 poin akurasi. Selisih 45 vs 43 (pcd)
  adalah dua foto, dan raw 39 vs 36 adalah tiga foto. Ini indikasi, bukan bukti.
- Selisih CV lebih meyakinkan (0.887 vs 0.787), tetapi CV bukan nested dan perbandingan
  MobileNet memakai grid dan keluarga model yang berbeda.
- Test v4 sudah berulang kali dianalisis oleh eksperimen lain, dan dataset ini adalah
  resplit foto lama. Evaluasi final di bawah tetap eksploratif. Konfirmasi final perlu foto
  botol fisik baru (`docs/CAPTURE_PAIRS.md`).
- Sudah diintegrasikan ke demo web bersama empat model pembanding. Pembanding DINOv3 belum dijalankan (butuh akses
  weights Meta/Hugging Face). Mengganti ke DINOv3 cukup lewat `--model`, selama
  `patch_size` membagi 224 (ViT-S/16 membagi).
- Jalankan ulang: `python dino_frozen.py train --data ../data/comvis_dataset_v4 --out <folder baru> --device cpu`
  lalu `verify`.

## Evaluasi final terkunci

`dino_test.py` mengunci konfigurasi, checksum checkpoint, identitas dataset, dan kode
sebelum membaca test. Hanya dua model utama cls+logreg dievaluasi, tanpa training
ulang. Lock dan receipt tersimpan pada folder hasil DINO.

| Cabang | Benar/47 | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Raw | 38 | 0.8085 | 0.8173 |
| PCD | 41 | 0.8723 | 0.8726 |

Delta PCD dari nilai penuh adalah +0.0553 pada test dan +0.1175 pada validation.
PCD test salah pada enam foto, empat normal dan dua label miring. Semua sebelas
label hilang dan sebelas penyok dikenali benar. Hasil tetap eksploratif dan tidak
dipakai mengganti pilihan konfigurasi. Classifier DINO juga diekspor sebagai
`portable_linear_heads.json`, dengan parity 188 prediksi fitur validation/test.
Ini menghindari pemuatan pickle sklearn 1.9.1 pada runtime ML sklearn 1.8.
