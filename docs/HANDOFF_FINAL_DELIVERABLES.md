# Handoff deliverable final, 7 Desember 2026

Branch: `deliverables/final-report` (turunan `feat/dino-frozen`, yang memuat PR Honiboni
`codex/v4-clahe-retraining` dan `codex/v4-label-context`). Tidak ada PR yang dibuat.

## Isi branch ini

| Deliverable | Lokasi | Status |
|---|---|---|
| Laporan LaTeX | `docs/laporan_final/main.tex`, `references.bib`, `figures/` | Draf terisi. **Belum dikompilasi** (tidak ada TeX di mesin penulis draf). |
| PPT final | `docs/PPT_Final_Kelompok15.pptx` (dibangun oleh `tools/build_final_ppt.py`) | 15 slide. **Belum dirender**, cek tata letak manual. |
| Figur laporan | `tools/make_report_figures.py` | Menghasilkan `docs/laporan_final/figures/`. |
| Kode PCD, ML, DL | `progress3_403030/` | Termasuk `dino_frozen.py`. |
| Dataset v4 | `data/comvis_dataset_v4/` | 156 foto, di repo (40 MB). |
| Demo | `demo/` | Backend FastAPI dengan enam model, frontend statis. |

## Status per luaran final (sesuai sheet TIMELINE Pengerjaan)

| Luaran | Status | Yang masih kurang |
|---|---|---|
| Laporan Final (PDF, LaTeX sesuai template) | **Belum jadi PDF.** Draf `.tex` ada. | Kompilasi di Overleaf, isi placeholder, cek halaman (butir 1, 2). |
| PPT Presentasi Final | Draf 15 slide ada, belum dirender. | Cek tata letak, isi placeholder, isi baris DINOv2 test, ganti screenshot demo (butir 2, 3, 7). |
| Source Code, GitHub | Ada di repo ini. | Repo harus publik saat penilaian, putuskan merge ke `main` (butir 5, 6). |
| Link Repository di laporan | Sudah tertulis di laporan. | Pastikan URL sesuai setelah repo/branch final ditentukan. |
| Dataset Primer, link publik beserta dokumentasi | Dataset v4 ada di repo. **Link publik dan dokumentasi akuisisi belum ada.** | Tautan akses publik, dokumentasi akuisisi (butir 2, 5). |
| Demo/Inferensi | Kode demo siap dan teruji lokal (HTTP = CLI = prediksi tersimpan). **Belum di-deploy, Docker belum di-build.** | Akun HF dan Vercel, deploy, isi `API_URL` (butir 4). |
| Eksperimen final PCD+ML vs Raw+DL vs PCD+DL | Ada di val dan test (kecuali DINOv2 test). | Evaluasi test DINOv2 (butir 3). |
| Ablasi/analisis pengaruh PCD | Ada: $\Delta$F1 raw vs PCD, ablasi CLAHE. Belum ada ablasi per tahap PCD (mis. hanya ROI vs ROI+filter). | Opsional bila waktu ada. |
| Kontribusi tiap anggota | **Placeholder.** | Diisi kelompok (butir 2). |
| Bukti akuisisi data sendiri di UB | **Belum ada di repo.** Aturan 8 di sheet mensyaratkan dokumentasi proses akuisisi dan contoh data mentah sebelum preprocessing. | Foto/dokumentasi proses pengambilan, taruh di laporan atau `docs/`. Foto asli lama ada di Drive, 54 foto baru asli (238 MB) hanya lokal. |

## Harus dikerjakan Honiboni / kelompok

1. **Kompilasi laporan di Overleaf.** Upload isi `docs/laporan_final/`, kompilasi dengan
   pdfLaTeX, lalu BibTeX. Perbaiki error bila ada. Cek jumlah halaman dan tabel yang
   melebar. Semua teks abu-abu `[Isi: ...]` harus diganti atau dihapus.
2. **Isi placeholder** di laporan dan PPT: nama mahasiswa 3, program studi, email,
   kontribusi aktual tiap anggota, lokasi/tanggal/kamera/jarak/pencahayaan akuisisi,
   pernyataan dataset, 2--3 penelitian terkait di Pendahuluan, waktu inferensi dan
   ukuran model (belum diukur), tautan demo publik, tautan dataset publik.
3. **Evaluasi DINOv2 pada data uji.** DINOv2 (`progress3_403030/results_v4_dino_v2s/`)
   dipilih sebagai model utama dari train-CV dan validasi, tetapi **belum diuji**.
   `dino_frozen.py` sengaja menolak split `test`. Tambahkan fungsi evaluasi test yang
   dijalankan sekali setelah konfigurasi dikunci (seperti `run.py lock` dan `test`), lalu
   isi baris DINOv2 di Tabel uji laporan, slide 9 dan 10, dan abstrak/kesimpulan.
   Test sudah berulang kali dianalisis, jadi sebut hasilnya eksploratif.
4. **Deploy demo.** Perlu akun Hugging Face (Space, SDK Docker) dan Vercel.
   - Bundle: `PYTHON=.venv/bin/python MODEL_DIR=progress3_403030/results_v4_baseline sh demo/deploy/build_space.sh`
     lalu unggah `build/hf_space`. Docker image belum pernah di-build (tidak ada Docker
     di mesin penulis).
   - Isi `window.API_URL` di `demo/frontend/config.js`, Vercel root dir `demo/frontend`.
   - Putuskan model default demo: bundle memakai `results/` v3.3 bila `MODEL_DIR` tidak
     diatur. Disarankan `results_v4_baseline` (CLAHE off, sama dengan DINOv2).
5. **Publikasi.** Repo harus publik saat penilaian (kata pemilik repo: aman). Dataset
   butuh tautan akses publik beserta dokumentasi akuisisi. Dataset v4 sudah di repo,
   tapi foto asli 54 foto baru (238 MB) tidak, dan foto asli lama ada di Drive.
6. **Branch dan PR.** `main` belum memuat apa pun dari pekerjaan ini. Putuskan urutan
   merge: `codex/v4-clahe-retraining` -> `codex/v4-label-context` -> `feat/dino-frozen`
   -> `deliverables/final-report` (atau squash). Tidak ada yang di-merge atau di-PR.
7. **Screenshot demo.** `docs/laporan_final/figures/demo_screenshot.png` (laporan Gambar demo dan slide 13) hanya menampilkan
   halaman dengan panel hasil kosong, karena server demo tidak bisa dijalankan saat draf dibuat.
   Ganti dengan screenshot demo hidup yang menampilkan kotak botol dan hasil enam model.
8. **Bagian Hasil demo web** sudah memakai angka validasi v4. Gate taste-skill tidak
   dijalankan ulang setelah perubahan terakhir. Marquee foto contoh ditandai carousel
   oleh checker (permintaan eksplisit), dan layout shift desktop 0,305 belum dilacak.
9. **Jadwal.** Sheet timeline menyebut presentasi final 2--3 Desember 2026. Cek tanggal
   yang berlaku.

## Hal yang perlu diwaspadai

- Dataset v4 tidak punya ID botol. Satu botol dapat muncul di train, validasi, dan test.
  Laporan menyebutkan ini sebagai keterbatasan.
- Test v4 adalah resplit foto lama dan sudah dipakai beberapa kali. Jangan menyebutnya
  evaluasi independen.
- Perbandingan DINOv2 dan MobileNetV3 memakai grid dan keluarga model berbeda. Selisih
  2--3 foto di validasi 47 foto tidak cukup untuk klaim kuat.
- Angka laporan diambil dari `results_v4_baseline/`, `results_v4_dino_v2s/`,
  `results_external/clahe_roi/`, dan `progress3_403030/V4_RETRAINING.md`. Jika ada run
  baru, perbarui tabel dan jalankan ulang `tools/make_report_figures.py` dan
  `tools/build_final_ppt.py`.

## Keputusan yang sudah dibuat (jangan dibuka ulang tanpa alasan)

- **Dataset:** sejak Progress 3 semua botol dianggap acak, ID botol tidak dipakai. Split murni acak per foto,
  40:30:30, seed 2026. Dataset v4 = 102 foto Progress 3 + 54 foto baru (7892--7946), dibagi ulang bersama.
- **Model utama:** DINOv2 ViT-S/14 beku + class token + regresi logistik (cabang PCD). MobileNetV3 sebagai
  pembanding. DINOv3 belum dicoba (butuh persetujuan lisensi Meta di Hugging Face). Tidak ada head native
  DINOv2 yang dicoba (HF checkpoint tidak punya).
- **CLAHE:** diuji sebelum Canny pada lokalisasi saja, bukan di classifier. IoU naik, klasifikasi tidak konsisten.
  Model final tidak memakai CLAHE. Hasil ada di `results_external/clahe_roi/` dan `results_external/clahe_ml/`.
- **Placeholder:** nama mahasiswa 3, kontribusi, dan detail akuisisi sengaja dikosongkan oleh pemilik proyek.
  Jangan diisi dengan tebakan.
- **Demo:** enam model (SVM, XGBoost, MobileNetV3 raw/PCD, DINOv2 raw/PCD). Stack: backend FastAPI di
  Hugging Face Space (Docker, CPU), frontend statis di Vercel. Marquee foto contoh adalah permintaan pemilik.
- **Branch:** tidak ada PR/merge yang dibuat. Push hanya ke branch fitur.

## Cara lanjut

1. `git checkout deliverables/final-report`
2. Kerjakan butir 1--9 di atas berurutan. Butir 3 (test DINOv2) dan 1 (kompilasi) paling mendesak.
3. Folder `progress3_403030/results_v4_baseline/`, `results_v4_clahe/`, dan sejenisnya tidak ada di git
   sebagai folder biasa. Pulihkan dulu dari arsip dengan `python tools/restore_v4_results.py`
   sebelum menjalankan `tools/make_report_figures.py` (butuh `results_v4_baseline`).
   `results_v4_dino_v2s/` sudah ada langsung di git.
4. Setelah angka berubah, jalankan ulang `tools/make_report_figures.py` dan `tools/build_final_ppt.py`,
   lalu perbarui tabel di `docs/laporan_final/main.tex`.
