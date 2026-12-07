# Laporan LaTeX Kelompok 15

`main.pdf` sudah dikompilasi dan diperiksa tampilannya, 6 halaman. Angka DINOv2 test
sudah terisi. Identitas lengkap, NIM, program studi dan email kedua anggota sudah diisi.
Seluruh 156 foto merupakan dataset lengkap. Bukti proses terpisah tidak diminta kelompok.
Demo presentasi menggunakan frontend dan backend localhost.

Template asli berhasil dibaca dari tautan pengganti yang diberikan pemilik:
https://drive.google.com/file/d/1b2jIp4cuQdtsHtUPedVt_B-KfT5-Mt_f/view

Document class, A4 dua kolom, margin 1.7 cm, jarak kolom 0.65 cm dan urutan
bagian cocok. Abstrak 188 kata dan keywords lima, sesuai rentang template.
Identitas Edesius Jaty Giovanni dan Alia Atikah Sana serta kontribusi sudah diisi.
Kelompok dua anggota mengikuti konfirmasi eksplisit pemilik, tanpa anggota rekaan.

## Memperbarui dan kompilasi

1. Edit `main.tex`. Isi informasi kelompok berdasarkan data sebenarnya, bukan perkiraan.
2. Untuk memperbarui angka/figur, dari root repo jalankan:
   ```bash
   python tools/restore_v4_results.py
   python tools/collect_final_metrics.py
   python tools/make_report_figures.py
   ```
3. Kompilasi dengan Tectonic dari folder ini:
   ```bash
   tectonic main.tex --keep-logs
   ```
   Alternatif Overleaf/TeX Live: pdfLaTeX dua kali. Upload **semua isi
   folder ini**, termasuk `fonts/` dan `figures/`. pdfLaTeX memakai Times, XeLaTeX/Tectonic
   memakai font Nimbus Roman OTF yang disertakan beserta lisensinya.
4. Buka PDF, cek tabel, gambar, identitas, dan semua penanda konfirmasi.
5. Dari root repo jalankan `python tools/verify_final_deliverables.py` untuk memeriksa
   angka tabel terhadap hasil asli, dataset dan aset demo. Jalankan juga
   `python tools/check_submission_style.py` untuk gaya notebook dan tanda baca PDF. Pemeriksaan kode tidak
   menggantikan verifikasi identitas, akuisisi, atau template dari dosen.

PDF, PPT dan tabel memakai 47 validation dan 47 test v4. Test sudah pernah digunakan
untuk pengembangan, jadi semua hasil test bersifat eksploratif. Jangan menggantinya
menjadi klaim evaluasi independen.

Revisi gaya memakai kalimat terhubung, technical jargon, koma dan titik pada prosa.
Bibliografi ditulis langsung di `main.tex`, sehingga BibTeX tidak diperlukan.
Metadata identitas notebook dipertahankan, markdown notebook hanya heading section.
