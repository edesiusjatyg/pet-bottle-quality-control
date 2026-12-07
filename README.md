# Inspeksi Visual Botol PET Aquviva 700 ml

Proyek akhir Pengolahan Citra Digital dan Visi Komputer, kelompok 15. Foto botol dikelompokkan ke
empat kelas (normal, penyok, label miring, label hilang) dan letak botol ditandai.

| Bagian | Lokasi |
|---|---|
| Kode PCD, fitur, ML, DL, DINOv2 | `progress3_403030/` (`vision.py`, `features.py`, `ml.py`, `deep_learning.py`, `dino_frozen.py`) |
| Dataset v4 (156 foto, 62/47/47) | `data/comvis_dataset_v4/` |
| Hasil eksperimen | `progress3_403030/results_v4_*/`, `results_external/`, `docs/DINOV2_RESULTS.md`, `progress3_403030/V4_RETRAINING.md` |
| Demo web (FastAPI + frontend statis) | `demo/` (lihat `demo/README.md`) |
| Laporan LaTeX dan PDF | [PDF](docs/laporan_final/main.pdf), [source](docs/laporan_final/) |
| PPT final | [PPT 15 slide](docs/PPT_Final_Kelompok15.pptx) |
| Status final deliverables | `docs/HANDOFF_FINAL_DELIVERABLES.md` |

## Satu notebook untuk source code

[`Aquviva_Final_Full_Pipeline.ipynb`](Aquviva_Final_Full_Pipeline.ipynb) memuat seluruh
source pipeline dalam satu file, termasuk pengunduh data terverifikasi, PCD, fitur
manual, SVM, XGBoost, MobileNetV3, DINOv2, evaluasi terkunci dan inferensi enam model.
Tidak perlu mengunduh `.py` dari repo. Notebook menuliskan modulnya sendiri dari cell
yang terbaca. Dataset dan pretrained weights tetap diperlukan. Profil default FULL,
profil sanity hanya pemeriksaan alur dan tidak menggantikan skor laporan.

## Hasil final dan status

DINOv2 utama, frozen class token + logistic regression, memperoleh test eksploratif
macro-F1 0.8173 pada raw dan 0.8726 pada PCD (41/47 benar). Konfigurasi dikunci
sebelum evaluasi, tanpa refit atau tuning test. Foto test telah digunakan dalam
pengembangan, jadi hasil bukan estimasi independen. Model dan dataset tetap v4.

Laporan PDF dan PPT 15 slide sudah dikompilasi/dirender. Identitas lengkap kedua anggota sudah diisi. Seluruh dataset lengkap berjumlah 156 foto. Template dosen sudah diverifikasi. Presentasi menggunakan frontend dan backend localhost. Frontend Vercel sudah aktif, backend publik tidak digunakan.

Dokumentasi dataset: [dataset v4](data/comvis_dataset_v4/README.md).
Pemeriksaan: `python tools/verify_final_deliverables.py`.
Demo enam model: ikuti [langkah lokal](demo/README.md).

## Menjalankan

```bash
python -m venv .venv && .venv/bin/pip install -r progress3_403030/requirements.txt transformers
# latih ulang dari dataset v4 (di mesin dengan GPU lebih cepat)
cd progress3_403030 && python run.py all --data ../data/comvis_dataset_v4 --output ../results_new
# DINOv2 frozen features
PYTHONPATH=. python dino_frozen.py train --data ../data/comvis_dataset_v4 --out results_new_dino --device cpu
```

Demo lokal dan deploy: `demo/README.md`. Dataset tidak memiliki ID botol, split bersifat acak per foto.
