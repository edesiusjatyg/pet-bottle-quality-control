# Final deliverables Kelompok 15

Program studi: Teknik Informatika, Fakultas Ilmu Komputer, Universitas Brawijaya.

| Anggota | NIM | Email | Kontribusi |
|---|---|---|---|
| Edesius Jaty Giovanni (Ivan) | 245150200111021 | edesiusjatyg@student.ub.ac.id | Seluruh dataset bersama Alia, deep learning |
| Alia Atikah Sana (Alia) | 245150207111053 | aliaatikah12@student.ub.ac.id | Seluruh dataset bersama Ivan, machine learning |

Seluruh 156 foto adalah dataset lengkap, tidak ada 54 foto lain yang masih kurang.
Angka 54 pada riwayat eksperimen adalah subset yang sudah termasuk dalam total 156.
Bukti proses akuisisi terpisah tidak diminta oleh pemilik.

| Deliverable | Lokasi dari root repository |
|---|---|
| Laporan PDF | `docs/laporan_final/main.pdf` |
| Source laporan LaTeX beserta referensi, font dan gambar | `docs/laporan_final/` |
| PPT final, 15 slide | `docs/PPT_Final_Kelompok15.pptx` |
| Source code satu notebook standalone | `Aquviva_Final_Full_Pipeline.ipynb` |
| Dataset lengkap, metadata dan split | `data/comvis_dataset_v4/` |
| Source pipeline modular | `progress3_403030/` |
| Frontend demo | `demo/frontend/` |
| Backend demo | `demo/backend/` |
| Panduan demo localhost | `demo/README.md` |
| Hasil akhir DINOv2 test eksploratif | `progress3_403030/results_v4_dino_v2s/final_test/` |
| Bukti verifikasi dan tabel seluruh model | `docs/final_verification/` |

Untuk presentasi jalankan frontend dan backend di localhost sesuai `demo/README.md`.
Tidak perlu akun Hugging Face, Vercel, API token atau training ulang.
Dependencies dan backbone DINOv2 membutuhkan internet pada setup pertama.
Lakukan uji upload satu foto pada laptop presentasi sebelum hari pelaksanaan.

Branch final: `deliverables/final-report`. Semua hasil test tetap eksploratif karena
split per foto dan penggunaan ulang foto selama pengembangan.
