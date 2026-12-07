# Status final deliverables, 7 Desember 2026

Branch kerja: `deliverables/final-report`. Perubahan hanya dipush ke branch ini.
Tidak ada merge ke `main` dan tidak ada deployment publik.

Ketentuan diperiksa dari tab **TIMELINE Pengerjaan**, baris 10–17, dan
**Job desk tiap kelompok**, pada spreadsheet proyek:
https://docs.google.com/spreadsheets/d/1XkvqfSqw5inH_kSkLVVVOnWBFcaxmOA4ijSBJxT6ves/edit

| Luaran | Yang sudah selesai | Yang masih perlu kelompok |
|---|---|---|
| Laporan PDF dari LaTeX | `docs/laporan_final/main.pdf`, 5 halaman. Test DINO, analisis, referensi terkait, benchmark dan screenshot hidup sudah terisi. | Identitas lengkap, prodi/email dan bukti proses akuisisi. Kontribusi Ivan/Alia sudah diisi sesuai arahan. Template asli dari tautan pengganti sudah diperiksa, struktur dan format utama cocok. |
| PPT final | `docs/PPT_Final_Kelompok15.pptx`, 15 slide. Angka test dan delta dari nilai penuh sudah disinkronkan. Seluruh slide dirender dan diperiksa. | Identitas lengkap dan bukti akuisisi. Kontribusi Ivan/Alia sudah terisi. |
| Source IPYNB tunggal | `Aquviva_Final_Full_Pipeline.ipynb` memuat seluruh source, download dataset, PCD, fitur, enam model, evaluasi dan inference. | Identitas lengkap tetap placeholder. |
| Source GitHub | PCD, ML, MobileNet, DINOv2, evaluasi terkunci, inference CLI dan demo ada dalam satu repo. | Kelompok memutuskan merge ke main nanti, bila diperlukan. Branch final langsung dapat dipakai. |
| Link repo di laporan | URL repo dan URL branch dataset sudah tercantum. | Cek akses dari akun penilai sebelum pengumpulan. |
| Dataset primer | 156 foto prepared RGB sebelum ROI, split tetap 62/47/47, dokumentasi `data/comvis_dataset_v4/README.md`, checksum diverifikasi. | File kamera penuh 54 foto baru dan bukti proses akuisisi belum disertakan. Lokasi UB, periode empat minggu, kamera iPhone, jarak 40–70 cm, sudut bervariasi dan keterlibatan bersama sudah dikonfirmasi. |
| Demo/inference | Enam model lolos 282 pemeriksaan HTTP/CLI/hasil validation tersimpan. Aset contoh dari train sudah disertakan. Paket backend Python terpisah lolos upload. | Akun HF/Vercel, Docker build dan deployment publik ditunda. Demo merupakan luaran opsional menurut tab Timeline, lokal sudah tersedia. |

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

IPYNB memuat 58 cell dan 16 modul source terbaca. Sebanyak 29 code cell sudah dijalankan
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

## Langkah yang masih menunggu pemilik

1. Lengkapi identitas lengkap dan prodi/email. Nama panggilan Ivan/Alia serta kontribusi dataset bersama, ML Alia, dan DL Ivan sudah dikonfirmasi.
2. Rincian akuisisi sudah diisi sesuai keterangan pemilik. Tambahkan bukti proses sebenarnya di UB. Metadata waktu file
   bukan pengganti waktu pengambilan. Jangan membuat foto bukti atau kontribusi rekaan.
3. Template dari tautan pengganti sudah tersedia dan diperiksa. Abstrak 194 kata, lima keywords, urutan bagian, A4 dua kolom, margin dan columnsep sudah sesuai.
4. Konfirmasi tenggat yang berlaku. Sheet masih mencantumkan final 2–3 Desember 2026.
5. Saat akun tersedia, ikuti `demo/README.md`, uji Docker, deploy HF dan Vercel, lalu
   tambahkan URL yang sudah berfungsi. Tidak ada akun atau layanan yang dibuat sekarang.
6. Sebelum mengumpulkan, buka laporan/PPT dan dataset melalui sesi tanpa login,
   pastikan semua penanda **Konfirmasi kelompok** sudah diselesaikan.
