# Bukti pemeriksaan final

- `notebook_check.json`: 29 code cell full pipeline lulus profil sanity, semua 156 foto.
- `template_check.json`: template asli, struktur, geometry, 194 kata abstrak dan lima keywords.
- `final_metrics.csv/json`: tabel terpilih validation/test, berasal dari metrik tersimpan.
- `final_metric_sources.json`: sumber dan SHA-256 setiap metrik.
- `tests.txt`: hasil 35 tes kode, tanpa skip.
- `demo/`: parity 282 prediksi HTTP, CLI, dan validation tersimpan.
- `benchmark/`: pengukuran CPU pada 12 foto validation, tanpa data test.
- `browser.json`: upload nyata dan pemeriksaan desktop/mobile, termasuk aset.
- `bundle_smoke.json`: paket backend terpisah, tidak setara dengan Docker build.
- `presentation_check.json`: struktur, tabel native dan geometri PPT.
- `deliverables_check.json`: pemeriksaan dataset dan konsistensi luaran, beserta blocker manusia.

Identitas dan kontribusi mengikuti konfirmasi pemilik. Dataset lengkap berjumlah 156 foto. Bukti proses terpisah tidak diminta. Template dosen sudah dapat diakses dan diperiksa. Metrik test bersifat eksploratif. Dataset dan model tidak diubah.

`submission_style.json` memeriksa heading-only markdown, kode tanpa komentar dan
docstring, hash modul embedded, serta tanda baca prosa hasil ekstraksi PDF.
