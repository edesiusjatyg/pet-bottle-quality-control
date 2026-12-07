# Status final deliverables, 7 Desember 2026

Branch final: `deliverables/final-report`. Tidak ada merge ke `main`.

Identitas lengkap, NIM, Teknik Informatika, dan email Edesius Jaty Giovanni (Ivan)
serta Alia Atikah Sana (Alia) sudah diisi di PDF, PPT, dan notebook.
Dataset lengkap adalah seluruh 156 foto. Subset 54 foto pada riwayat eksperimen
sudah termasuk di dalamnya, bukan berkas tambahan yang belum diserahkan.
Bukti proses akuisisi terpisah tidak diminta pemilik.

Daftar lokasi setiap deliverable: [FINAL_DELIVERABLES.md](FINAL_DELIVERABLES.md).

Laporan LaTeX/PDF, PPT 15 slide, IPYNB standalone, dataset, kode pipeline, dan demo
lokal sudah disiapkan. Template asli sudah diverifikasi dari tautan pemilik.
Frontend Vercel sudah aktif di https://pet-bottle-quality-control.vercel.app/,
masih mengarah ke API localhost. Presentasi akan memakai frontend dan backend
localhost. Tidak diperlukan deployment Hugging Face atau backend publik.

## Hasil DINOv2 test yang dikunci

Model utama tetap DINOv2 ViT-S/14 frozen, class token + logistic regression, CLAHE off.
Tidak ada refit, hyperparameter baru, pemilihan ulang, perubahan label atau split.

| Cabang | Benar/47 | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Raw | 38 | 0.8085 | 0.8173 |
| PCD | 41 | 0.8723 | 0.8726 |

Konfigurasi dikunci di `results_v4_dino_v2s/final_test_lock.json` sebelum gambar test
baru dibaca oleh evaluator. Semua output dan receipt berada di `final_test/`.
Perintah `dino_test.py test` menolak pengulangan. Test v4 telah digunakan eksperimen
lain dan merupakan resplit foto lama, jadi hasil tetap **eksploratif**.

## Validasi teknis

IPYNB memuat 58 cell dan 16 modul source tanpa komentar atau docstring. Markdown hanya berisi heading section. Identitas disimpan dalam metadata notebook. Sebanyak 29 code cell sudah dijalankan
berurutan dalam folder bersih memakai profil sanity pada semua 156 foto, mencakup
training enam model, lock/test, tabel, confusion matrix dan inference. Profil FULL
tetap default untuk pengguna. Hasil sanity tidak menggantikan metrik laporan.


- 35 unit/regression tests lulus, tanpa skip, dengan dataset v4.
- 156 foto prepared dan 156 versi dl224 cocok dengan checksum metadata.
- 12 baris tabel final cocok dengan sumber metrik, laporan dan tabel native PPT.
- 282 prediksi enam model cocok pada HTTP, CLI dan hasil validation tersimpan.
- Head linear DINO portabel cocok pada 188 prediksi fitur validation/test. Tidak
  memuat pickle DINO sklearn 1.9.1 ke runtime ML sklearn 1.8, tanpa training ulang.
- Browser desktop 1440 dan mobile 390: enam hasil muncul, kotak terlihat, tidak ada
  HTTP aset gagal atau overflow. CLS yang diamati pada sesi ini 0, bukan jaminan
  hasil audit performa di perangkat atau jaringan lain.
- Benchmark 12 foto validation, tiga/kelas, warm CPU: median 0.321 s, p95 0.425 s.
  Mencakup ROI, fitur dan enam prediksi, mengecualikan upload/decode/preview/jaringan.
- Paket Python deployment diperiksa terpisah. Docker image belum dibangun.

Bukti terstruktur: `docs/final_verification/`. Mulai pemeriksaan ulang dengan
`python tools/verify_final_deliverables.py`.

## Persiapan presentasi di laptop pemilik

1. Clone branch final dan ikuti `demo/README.md` untuk instalasi serta pemulihan checkpoint.
2. Jalankan backend dan frontend, cek `/health`, lalu unggah satu foto.
3. Unduhan awal backbone membutuhkan internet. Setelah cache tersedia, inferensi lokal
   dapat dijalankan tanpa backend cloud. Kedua terminal harus tetap menyala saat demo.
4. Buka PDF, PPT dan notebook sebelum mengumpulkan, lalu sesuaikan nama berkas/arsip
   dengan instruksi pengumpulan dosen yang berlaku.

Tidak ada data identitas, bukti proses, atau tambahan foto yang masih diminta.
Pengujian di laptop presentasi tetap perlu dilakukan oleh pemilik karena lingkungan
hardware dan sistem operasi berbeda dari lingkungan verifikasi.

Laporan diperluas menjadi 6 halaman dengan technical jargon berbahasa Inggris serta
prosa yang memakai koma dan titik. Revisi notebook telah dijalankan ulang pada
29 code cell dengan profil sanity. Pemeriksaan gaya ada di `submission_style.json`.
