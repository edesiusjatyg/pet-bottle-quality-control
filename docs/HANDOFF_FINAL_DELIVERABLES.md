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
