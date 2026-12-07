# Progress3 v3.3 — split 40:30:30 dan augmentasi

Seluruh hasil v4 kini tersedia di [`artifacts/v4/`](../artifacts/v4/).
Pulihkan dengan `python tools/restore_v4_results.py` dari root repository.
Mulai kelanjutan pipeline DINO dari [`docs/DINO_HANDOFF.md`](../docs/DINO_HANDOFF.md).

Eksperimen lanjutan area label, fallback ROI aman, dan resolusi 224/320 ada pada
[`docs/V4_REGION_RESULTS.md`](../docs/V4_REGION_RESULTS.md). Modul baru
`region_experiment.py` memakai train-only CV dan tidak mengevaluasi kandidat
baru pada test lama. Hasilnya belum menunjukkan peningkatan validation.

## Retraining v4: 156 foto dan CLAHE

Dataset baru ada pada `../data/comvis_dataset_v4`: 62 train, 47 validation,
47 test, random stratified per foto, seed 2026. Dataset menggabungkan 102 foto
lama dan 54 foto baru. Seluruh model memakai split CSV yang sama. Test merupakan
resplit eksploratif, bukan kumpulan foto baru yang independen dari pengembangan.

Jalankan dari **root repository**, dengan dependency pada `requirements-base.txt`
dan PyTorch/torchvision yang sesuai mesin. Eksekusi v4 memakai versi CPU yang sama
dengan `requirements-tested.txt`.

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r progress3_403030/requirements-base.txt

python progress3_403030/run.py all \
  --data data/comvis_dataset_v4 --output runs/v4_clahe \
  --device auto --clahe-edge 2 --clahe-tile 8 \
  --ml-folds 5 --dl-folds 3 --head-epochs 20 --fine-epochs 8 \
  --batch-size 16 --augmentation-copies 5 --glcm-distances 1 2 4
```

Untuk kontrol, gunakan output baru dan `--clahe-edge 0` dengan parameter lain
yang sama. Default CLI tetap 0 untuk kompatibilitas hasil lama. Melanjutkan
run ML ke DL tanpa flag CLAHE akan mewarisi konfigurasi tersimpan. Mengganti
preprocessing pada direktori hasil yang sama ditolak.

CLAHE diterapkan pada kanal L sebelum Canny untuk **lokalisasi ROI**.
Crop mengambil piksel RGB asli, tanpa CLAHE tambahan pada crop atau cap masking.
Konfigurasi disimpan dalam kedua `*_selected_config.json` dan dibaca oleh
evaluasi, verifikasi, penjelasan, CLI prediksi, serta backend web. Raw DL tetap
menerima seluruh gambar asli. Tidak ada monkey patch proses/global untuk
mengaktifkan CLAHE.

ML memakai 62 foto train asli. DL memakai original + 5 augmentasi, yaitu
372 views dari 62 foto, bukan 372 foto primer. Pemilihan hyperparameter
menggunakan train-only CV. Validation dilaporkan setelah seleksi. Test tidak
dijalankan oleh perintah training di atas.

Setelah konfigurasi dikunci, evaluasi test satu kali:

```bash
python progress3_403030/run.py lock --data data/comvis_dataset_v4 --output runs/v4_clahe
python progress3_403030/run.py test --data data/comvis_dataset_v4 --output runs/v4_clahe --device auto
```

Arsip hasil retraining yang diserahkan terpisah berisi `results_v4_baseline/`
dan `results_v4_clahe/`. Ekstrak arsip di root repository untuk menggunakan
checkpoint baru. Ringkasan perbandingan ada pada `V4_RETRAINING.md`.
Folder hasil lama tetap utuh.
Bagian berikut mendokumentasikan eksperimen historis v3.3 dengan 102 foto.

Untuk mereproduksi pembanding **native head** sesuai PPT 3, jalankan dari root:

```bash
python progress3_403030/head_comparison.py train \
  --data data/comvis_dataset_v4 --output runs/v4_heads_clahe \
  --device auto --clahe-edge 2 --clahe-tile 8 \
  --folds 5 --cv-seeds 2026 42 7 --epochs 20 --augmentation-copies 5
python progress3_403030/head_comparison.py verify \
  --data data/comvis_dataset_v4 --output runs/v4_heads_clahe --device auto
```

Gunakan output baru dan `--clahe-edge 0` untuk kontrol baseline. Konfigurasi
CLAHE ikut disimpan pada provenance cache, prediksi dan penjelasan head comparison.
Folder hasil tambahan ada dalam arsip terpisah, bukan checkpoint default demo.

Paket mandiri untuk eksperimen pembagian ulang dataset yang diminta. Label dan 102 foto primer tetap sama; split dibuat ulang secara random stratified per foto dengan seed 2026.

Mulai dari `summary/REPORT_403030.md`, `summary/test_results.csv`, dan `summary/test_comparison.png`. Notebook GPU: **Progress3_403030_GPU.ipynb**.

## Dataset

| Split | Label hilang | Label miring | Normal | Penyok | Total |
|---|---:|---:|---:|---:|---:|
| Train | 9 | 11 | 11 | 9 | 40 |
| Validation | 8 | 8 | 8 | 7 | 31 |
| Test | 7 | 9 | 8 | 7 | 31 |

Pembulatan dari 102 foto menghasilkan 40/31/31. Folder `data/comvis_dataset_403030` berisi metadata, CSV split, prepared RGB JPEG maksimal 1024 px, dan salinan input 224 sebelumnya. Semua training membaca `images/`, bukan PNG 224. Full-resolution originals tidak diduplikasi; byte prepared images yang dipakai untuk training sudah dibundel dan checksum-nya diverifikasi.

`prior_split` adalah keanggotaan pada dataset sebelumnya, bukan predictor. `prior_to_new_split_counts.csv` mencatat perpindahannya. Semua model hanya menerima piksel atau daftar fitur eksplisit; nama file, nomor foto, dan metadata split tidak menjadi fitur.

## Augmentasi

Default: original + **5 augmentasi** per parent train = **240 views dari 40 foto primer**.

- Brightness 0.85–1.15 dan contrast 0.90–1.10.
- Rotasi seluruh gambar ±6° dan translasi ±2% ukuran input.
- Gaussian noise σ 1–6 pada skala RGB 0–255, probabilitas 0.6 pada view augmented.
- Gaussian blur radius 0.1–0.7 piksel pada input classifier, probabilitas 0.5.
- Original tetap disertakan; validation/test tidak menerima noise, blur, atau augmentasi lainnya.

Contoh: `augmentation_examples.jpg`. Seluruh parameter per-view disimpan pada lineage CSV. Augmentasi dibangkitkan secara deterministik oleh kode; tidak ada klaim bahwa 240 views adalah foto/botol independen baru.

Pada CV, semua view milik parent heldout dikeluarkan dari training fold. Parameter augmentasi raw dan PCD sama. ML klasik tetap menggunakan **40 foto asli tanpa augmentasi**, sehingga perbandingan ML vs DL merupakan perbandingan pipeline lengkap yang juga berbeda dalam penggunaan augmentasi.

## Eksperimen dan isi output

`results/`:

- SVM dan XGBoost dari 64 fitur bentuk/label/tekstur; median imputer dan normal-reference fit hanya pada fold train; StandardScaler pada SVM.
- MobileNetV3-Large ImageNet V2, full-image/raw dan ROI/PCD.
- Frozen head LR 0.001/0.003 dan partial fine-tuning dua block terakhir. Head 20 epoch, partial tambahan 8 epoch.
- Grid GLCM **d = 1/2/4**, tetap dapat dituning.
- ML 5-fold CV; DL frozen/partial 3-fold CV. Pilihan strategi DL menggunakan mean macro-F1 pasangan raw/PCD.

`results_head_comparison/`:

- Linear head 960→4 sebagai kontrol.
- Retained native head: **pretrained frozen 960→1280 → Hardswish → Dropout → output baru 1280→4**. Hanya 5.124 parameter output yang dilatih.
- CNN frozen → StandardScaler → RBF-SVM, C 0.1/1/10 dan gamma scale/0.0001/0.01.
- Semua family memakai 5-fold × tiga seed CV 2026/42/7, pada input dan parent yang sama.
- Tidak ada custom MLP baru. Native projection benar-benar berasal dari bobot ImageNet asli dan disertakan untuk rerun offline.

Total **14 checkpoint classifier** tersimpan: 8 dari eksperimen utama dan 6 dari head comparison. Beberapa checkpoint linear merupakan kontrol yang sama; `summary/linear_control_equivalence.json` membuktikan 204 prediksi identik antarscript.

Kedua kelompok memakai CNN awal ImageNet yang sama; tidak memuat backbone fine-tuned dari eksperimen lama. PCD menggunakan ROI/alignment heuristik yang sama dan tidak menambahkan CLAHE.

## Menjalankan ulang di GPU

Hasil yang disertakan dijalankan pada **CPU Linux**, bukan GPU. Kode mendukung CUDA; jalur CUDA belum dieksekusi di mesin ini. Gunakan Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-base.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Untuk CPU, gunakan index PyTorch `https://download.pytorch.org/whl/cpu` dan `--device cpu`. Di GPU VRAM 8 GB, mulai batch 16; turunkan ke 8 jika diperlukan. Backbone dan native projection sudah dibundel sehingga training tidak perlu mengunduh bobot lagi. RBF-SVM tetap berjalan di CPU; ekstraksi CNN bisa memakai GPU.

Jalankan dua eksperimen lengkap dari folder ini:

```bash
python run.py all \
  --data data/comvis_dataset_403030 --output runs/gpu_primary \
  --device cuda --augmentation-copies 5 \
  --head-epochs 20 --fine-epochs 8 \
  --glcm-distances 1 2 4 --evaluate-test

python head_comparison.py all \
  --data data/comvis_dataset_403030 --output runs/gpu_heads \
  --device cuda --augmentation-copies 5 \
  --folds 5 --cv-seeds 2026 42 7 --epochs 20 --evaluate-test

python head_analysis.py --output runs/gpu_heads

python summarize_403030.py \
  --data data/comvis_dataset_403030 \
  --primary runs/gpu_primary --heads runs/gpu_heads --out runs/gpu_summary
```

Gunakan output baru setiap retraining. Hilangkan `--evaluate-test` saat development. Script mengunci konfigurasi sebelum evaluasi test dan menolak evaluasi test kedua pada output yang sama. Mengganti output tidak membuat dataset test menjadi independen.

Notebook menyediakan command yang sama dan konfigurasi batch/epoch/ukuran input. `--size 320` juga didukung sebagai eksperimen tersendiri, dibangun dari prepared JPEG sampai 1024 px. Perubahan seed training/CV tidak mengubah split CSV. Untuk membangun ulang split, gunakan `prepare_403030.py` dengan dataset sumber secara eksplisit dan destination baru; default seed 2026 mereproduksi split ini.

## Prediksi dan penjelasan

```bash
python predict.py --image /path/foto.jpg --results results --model all --device cpu

python head_comparison.py predict --image /path/foto.jpg \
  --output results_head_comparison --model all --device cpu

python run.py verify --data data/comvis_dataset_403030 --output results --device cpu
python head_comparison.py verify --data data/comvis_dataset_403030 --output results_head_comparison --device cpu
python -m unittest discover -s tests -v
```

Semua prediksi validation yang tersimpan telah dicek setelah reload checkpoint: **248** untuk model utama dan **186** untuk head comparison. Pada head native, CNN dan projection tetap frozen; pada partial fine-tuning, pembaruan block backbone dan BN running stats yang tetap diperiksa terpisah.

Feature importance hanya pada validation, tanpa refit. Model neural menggunakan Grad-CAM; RBF menggunakan input occlusion 4×4, bukan Grad-CAM. Channel CNN adalah fitur laten dan peta-peta ini tidak membuktikan sebab-akibat ketergantungan background. Manual ROI IoU dan angle MAE masih memerlukan anotasi manusia; template train/validation disediakan.

## Batas perbandingan

Data 40:30:30 dan augmentasinya berubah bersamaan dibanding versi sebelumnya. Skor test versi 60:20:20 dan 40:30:30 **tidak mengisolasi efek split atau augmentasi**, karena isi test serta jumlah original train berbeda.

Pada split ini tidak ada foto/byte pixel identik yang menyeberang split. Namun, semua 102 foto sudah digunakan dalam pengembangan sebelumnya; 31 test baru mencakup 18 mantan train, 6 mantan validation, dan 7 mantan test. Ini tetap eksperimen resplit eksploratif. Identitas botol fisik belum diketahui sehingga independensi botol belum dijamin.

Pilihan model mengikuti train CV. Model dengan test tertinggi tidak otomatis menggantikan pilihan tersebut. Mean CV adalah kriteria seleksi, bukan nested-CV estimate; SD fold/seed bukan confidence interval.

Paket hasil sebelumnya, yang tidak diubah: https://drive.google.com/file/d/1nY1NjKTLrM1FIgEHNdRjGS_RJ_E7_c-x/view
