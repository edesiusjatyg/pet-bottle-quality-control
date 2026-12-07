# Dataset primer Aquviva v4

Dataset klasifikasi empat kelas botol PET Aquviva 700 ml untuk Kelompok 15.
Versi: `v4_split40_30_30_156photos`. Lokasi folder publik pada branch final:
https://github.com/edesiusjatyg/pet-bottle-quality-control/tree/deliverables/final-report/data/comvis_dataset_v4

## Isi dan pembagian

| Kelas | ID | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|---:|
| label_hilang | 0 | 14 | 11 | 11 | 36 |
| label_miring | 1 | 17 | 13 | 12 | 42 |
| normal | 2 | 16 | 12 | 13 | 41 |
| penyok | 3 | 15 | 11 | 11 | 37 |
| Total | | 62 | 47 | 47 | 156 |

1. `images/{train,val,test}/`: foto RGB sebelum ROI/PCD, orientasi EXIF sudah diperbaiki dan sisi terpanjang diperkecil ke 1024 piksel. Ini bukan semua file kamera resolusi penuh.
2. `dl224/`: versi letterbox 224. Jalur training juga membangun input dari `images/` sesuai konfigurasi model.
3. `metadata.csv`: ID foto, nama sumber, sumber yang tercatat, label, dimensi sumber, checksum piksel, checksum prepared, dan split.
4. `splits/*.csv`: keanggotaan tetap setiap split.
5. `dataset_revision.json`: rasio, seed, dan batasan versi ini.

## Asal data dan akuisisi

V4 menggabungkan 102 foto dari Progress 3 dan 54 foto tambahan bernomor 7892 sampai 7946. Handoff kelompok menyatakan akuisisi primer dilakukan sendiri di lingkungan Universitas Brawijaya. Ivan dan Alia mengerjakan seluruh dataset bersama. Akuisisi berlangsung sekitar satu bulan/empat minggu, dengan tahapan mingguan tanpa pembatas fase formal, memakai iPhone pada jarak sekitar 40–70 cm. Sudut mencakup frontal/tegak lurus dan miring sekitar 45 derajat, berdasarkan perkiraan pengambil data, bukan anotasi per foto. Lokasi UB yang lebih spesifik, tanggal pasti, kondisi cahaya/latar per sesi belum dicatat per foto dalam repo. Normal dipotret seperti biasa. Label miring dibuat dengan melepas lalu memasang label secara miring, label hilang saat label dilepas, dan penyok dibuat setelah label dipasang kembali. Tanggal pembuatan/modifikasi file di metadata bukan otomatis tanggal pengambilan foto.

Foto kamera lama dirujuk melalui `source_url` pada metadata dan folder Drive proyek. Seluruh 156 foto adalah dataset lengkap kelompok, sebagaimana dikonfirmasi pemilik. Angka 54 di atas hanya riwayat subset yang sudah termasuk dalam total 156, bukan foto yang belum dikumpulkan. Bukti proses terpisah tidak diminta oleh kelompok. Versi repo memiliki sisi panjang 1024 piksel, bukan berkas kamera resolusi penuh. Tidak ada lisensi dataset baru yang ditetapkan oleh perubahan ini.

## Label dan protokol

Label kelas mengikuti awalan nama file sumber. Definisi operasional: normal, badan penyok, label miring, atau label hilang. Ini klasifikasi satu label per foto, bukan anotasi lokasi setiap cacat. Cacat gabungan dapat menimbulkan ambiguitas dan perlu aturan kelas yang diverifikasi kelompok. Kotak botol pada demo adalah hasil algoritme, bukan ground truth lokasi cacat.

Split stratified random per foto, 40:30:30, seed 2026. Identitas botol fisik tidak dicatat, sehingga satu botol dapat muncul pada beberapa split. Test merupakan resplit foto lama dan telah dianalisis berulang kali, jadi hasil test bersifat eksploratif. Jangan mengklaim evaluasi independen pada botol baru.

Augmentasi tidak disimpan sebagai foto primer tambahan. Lima salinan per parent hanya dibuat dalam fitting fold. Original dan seluruh salinannya harus selalu berada pada fold yang sama. Validation/test hanya memakai original, tanpa augmentasi.

## Memeriksa kelengkapan

Dari root repository:

```bash
python tools/verify_final_deliverables.py
```

Laporan dan PPT masih memerlukan konfirmasi identitas anggota dan rincian akuisisi. Rencana pengambilan data berikutnya ada di `docs/CAPTURE_PAIRS.md`.
