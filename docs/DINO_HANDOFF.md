# Handoff eksperimen DINO, 7 Desember 2026

## Mulai dari branch ini

`codex/v4-label-context` memuat seluruh perubahan dari
`codex/v4-clahe-retraining`, termasuk kode retraining, konsistensi preprocessing
pada demo, native-head controls, dan eksperimen region/resolusi. PR #2 bergantung
pada PR #1. Keduanya belum di-merge. Deployment demo aktif belum diganti.

```bash
git clone --branch codex/v4-label-context https://github.com/edesiusjatyg/pet-bottle-quality-control.git
cd pet-bottle-quality-control
python tools/restore_v4_results.py
```

Perintah restore hanya memakai standard library Python 3.12+. Semua 1.710 file
hasil v4 tersedia dalam arsip terpecah di `artifacts/v4/`, termasuk checkpoint,
embedding cache, prediksi per foto, trial CV, confusion matrix, Grad-CAM, log,
provenance dan audit visual. Manifest menyimpan ukuran dan SHA-256 setiap file.
Ringkasan yang bisa dibaca langsung tersedia di `artifacts/v4/previews/`.

## Temuan yang sudah diuji

- Dataset v4 memiliki 156 foto original, 62 train, 47 validation, 47 test.
  Urutan kelas adalah `label_hilang`, `label_miring`, `normal`, `penyok`.
  Identitas botol fisik belum diketahui, jadi independensi antar-botol belum
  dapat dijamin. Dataset lama dan versi PPT memakai split berbeda.
- CLAHE yang diuji diterapkan sebelum Canny untuk lokalisasi ROI. Classifier
  menerima crop RGB asli, bukan gambar yang kontrasnya diubah CLAHE. Raw DL
  tidak menggunakan ROI/CLAHE. Jangan menyamakan eksperimen ini dengan CLAHE
  langsung pada input classifier.
- CLAHE tidak konsisten memperbaiki generalisasi. Pada native PCD LR 0.003,
  test macro-F1 berubah 0.7706 menjadi 0.7445. Pada LR 0.001, 0.7237 menjadi
  0.7276 dengan accuracy tetap 34/47. Rincian ada di
  [`V4_RETRAINING.md`](../progress3_403030/V4_RETRAINING.md).
- Eksperimen enam region/resolusi belum mengonfirmasi peningkatan. Kontrol
  bottle 224 mendapat validation F1 0.9177. Guarded 320 terpilih dari train CV,
  tetapi validation F1 0.8550. Label-context 224 mendapat 0.8570.
- Satu kegagalan crop nyata adalah `normal01.jpg`, yang menjadi area dasar
  botol. Namun, input lain yang cukup utuh juga salah. Guard menyeluruh belum
  terbukti meningkatkan validation. Nilai sudut/mask merupakan fitur ML,
  bukan input numerik CNN. Jangan menganggap salah mask otomatis menyebabkan
  salah prediksi CNN.
- Model native + CLAHE lama menghasilkan 13 error test. Sebanyak 7 normal dan
  4 penyok diprediksi label miring. Cacat gabungan perlu verifikasi fisik dan
  aturan kelas, tanpa otomatis mengganti label dari confidence model.
- 29 tes kode lulus tanpa skip pada implementasi eksperimen sebelumnya.
  Sebanyak 282 prediksi validation enam model region cocok saat reload dan
  penghitungan ulang fitur. Rincian dan batasan ada di
  [`V4_REGION_RESULTS.md`](V4_REGION_RESULTS.md).

## Kandidat berikutnya: DINOv3 frozen

Pipeline DINO belum diimplementasikan atau dilatih. DINOv2 sebelumnya disarankan
sebagai kandidat frozen-feature yang mapan, bukan karena DINOv3 tidak cocok.
Setelah memeriksa sumber resmi, kandidat awal yang disarankan adalah **DINOv3
ViT-S/16 pretrained LVD-1689M**, 21 juta parameter. DINOv2 ViT-S/14 dapat menjadi
pembanding opsional. Belum ada bukti DINOv3 mengalahkan MobileNet pada dataset ini.

Sumber resmi Meta menyediakan penggunaan frozen class token dengan logistic
regression, dan class token + mean patch tokens dengan linear classifier.
Mulai dari frozen backbone dan classifier kecil. Fine-tuning dipertimbangkan
setelah baseline tersebut dievaluasi. Akses weights mengikuti proses resmi
Meta/Hugging Face dan DINOv3 License. Weights DINO belum diunduh atau disertakan.
Jangan menyimpan token, credential, atau URL unduh bertanda tangan dalam repo.

Rencana implementasi yang disarankan:

1. Pertahankan 62/47/47 untuk perbandingan pertama dengan hasil yang ada.
   Gunakan split parent/fold yang sama, seed 2026/42/7 dan macro-F1 sebagai
   metrik utama. Augmentasi hanya pada parent di fitting fold. Heldout fold,
   validation dan test menggunakan original.
2. Mulai pada input 224, kelipatan patch size 16. Pertahankan rasio gambar
   dengan letterbox, sehingga center crop tidak diam-diam membuang badan
   botol. Gunakan RGB dan normalisasi pretrained yang didokumentasikan.
   Bandingkan raw dengan ROI lama, CLAHE off sebagai kontrol awal. Bekukan
   preprocessing sebelum mengevaluasi heldout. Jangan memakai guard 320
   sebagai upgrade yang sudah terbukti.
3. Cache fitur frozen dengan identitas dataset, SHA weights/source,
   preprocessing, parent ID dan augmentation index. `eval()` dan
   `inference_mode()` diperlukan saat ekstraksi. Pertama coba class token +
   logistic regression. Tambahan class+mean-patch dan SVM adalah ablation,
   bukan alasan menambah pencarian tanpa batas.
4. Fit scaler dan classifier hanya pada fitting fold. Pilih regularisasi
   melalui train CV. Pertahankan semua augmentasi satu foto pada fold yang
   sama. Laporkan CV per fold, validation macro-F1, confusion matrix, serta
   perubahan prediksi per foto dibanding kontrol MobileNet.
5. Kunci pilihan sebelum evaluasi akhir. Test v4 sudah berulang kali dianalisis
   dalam pengembangan dan merupakan resplit foto lama. Jangan menyebutnya
   evaluasi independen. Kandidat region baru belum dievaluasi pada test.
   Siapkan foto botol fisik baru untuk konfirmasi akhir, memakai
   [`CAPTURE_PAIRS.md`](CAPTURE_PAIRS.md).
6. Simpan konfigurasi inference dan verifikasi parity ekstraksi fitur saat
   training, reload, CLI dan demo. Integrasikan model ke web setelah tersedia
   checkpoint dan hasil yang mendukungnya. Demo saat ini belum memakai DINO.

Menggabungkan 62 train + 47 validation menjadi 109 foto development adalah
**usulan terpisah yang belum diterapkan**. Lakukan hanya jika aturan tugas
mengizinkan perubahan rasio 40:30:30. Jika dipakai, seleksi memakai CV pada
development dan refit final pada 109. Skor 47 validation lama tidak lagi valid
sebagai heldout. Keanggotaan 47 test tetap dan keterbatasan riwayatnya tetap
harus dicatat. Gunakan learning curve untuk mengukur manfaat tambahan data.

## Lokasi kode yang dapat digunakan ulang

| Kebutuhan | Lokasi |
|---|---|
| Dataset dan checksum split | `data/comvis_dataset_v4/`, `progress3_403030/common.py` |
| ROI, CLAHE config, letterbox | `progress3_403030/vision.py` |
| Augmentasi dengan parent lineage | `progress3_403030/deep_learning.py`, `region_experiment.py` |
| Repeated CV dan parent indexing | `progress3_403030/head_comparison.py` |
| Native baseline dan eksperimen input | `progress3_403030/region_experiment.py` |
| Evaluasi/prediksi tersimpan | `progress3_403030/results_v4_*/` setelah restore |
| Demo dan pemeriksaan parity | `demo/`, `tools/verify_demo.py` |

## Referensi primer

- [DINOv3 repository dan akses weights](https://github.com/facebookresearch/dinov3)
- [DINOv3 model card, frozen features dan input patch size](https://github.com/facebookresearch/dinov3/blob/main/MODEL_CARD.md)
- [DINOv3 paper](https://arxiv.org/abs/2508.10104)
- [DINOv2 model card](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md)
- [Cross-validation scikit-learn](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Learning curves scikit-learn](https://scikit-learn.org/stable/auto_examples/model_selection/plot_learning_curve.html)

Handoff ini menyiapkan kelanjutan pekerjaan. Tidak ada klaim skor DINO, dataset
baru, label baru, atau deployment baru yang belum benar-benar dijalankan.
