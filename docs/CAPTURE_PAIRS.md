# Protokol pasangan foto untuk inspeksi botol

Tujuan: memisahkan cacat fisik dari pose, background, dan cahaya. Protokol ini
belum menghasilkan foto baru. Akuisisi dan verifikasi kondisi fisik tetap
dikerjakan anggota kelompok. Gunakan tipe dan desain label botol yang sama.

Untuk satu `bottle_id`, ambil setiap kondisi normal, label miring, label hilang,
dan penyok pada empat situasi berikut. Satu faktor diubah setiap kali.

| Kode | Pose | Background | Cahaya |
|---|---|---|---|
| A | Frontal, botol tegak | Abu-abu doff | Diffuse standar |
| B | Seluruh botol dimiringkan sekitar 10° | Sama dengan A | Sama dengan A |
| C | Sama dengan A | Background kedua | Sama dengan A |
| D | Sama dengan A | Sama dengan A | Cahaya samping untuk pembanding |

Target ilustratif: 16 foto per botol, bukan keharusan mengubah dataset lama.
Untuk foto label miring, ubah label secara fisik. Pada pasangan B, miringkan
seluruh botol dengan posisi label terhadap badan tetap. Jangan mengubah label
normal menjadi miring melalui augmentasi bagian label.

Urutan kerja fisik: normal, label miring, label hilang, pasang label kembali,
lalu penyok terakhir. Catat bekas lem, kerutan, label yang ikut miring akibat
penyok, dan cacat gabungan. Jangan menyimpulkan label dari prediksi model.
Jika definisi kelas tunggal tidak menampung kondisi tersebut, minta verifikasi
anggota kelompok dan catat aturan prioritasnya sebelum fitting.

Catat `bottle_id`, `capture_id`, kondisi fisik, pasangan foto, background, cahaya,
pose, dan status verifikasi. Pisahkan berdasarkan botol fisik sebelum augmentasi.
Sisihkan botol baru untuk evaluasi akhir setelah konfigurasi model dikunci.
Seluruh foto dari botol yang sama harus tetap satu split.

Gunakan cahaya diffuse untuk mengurangi pantulan. Backlight dapat dicoba terpisah
untuk siluet, tetapi jangan menganggapnya otomatis baik untuk tekstur label.
Kamera, exposure, framing dan jarak dicatat agar perubahan dapat ditelusuri.

Simpan foto resolusi penuh dan versi prepared. Jangan mengganti file dataset v4
yang sudah dipakai. Tambahkan versi dataset baru dengan metadata dan checksumnya.
