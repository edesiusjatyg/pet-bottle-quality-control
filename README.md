# Inspeksi Visual Botol PET Aquviva 700 ml

Proyek akhir Pengolahan Citra Digital dan Visi Komputer, kelompok 15. Foto botol dikelompokkan ke
empat kelas (normal, penyok, label miring, label hilang) dan letak botol ditandai.

| Bagian | Lokasi |
|---|---|
| Kode PCD, fitur, ML, DL, DINOv2 | `progress3_403030/` (`vision.py`, `features.py`, `ml.py`, `deep_learning.py`, `dino_frozen.py`) |
| Dataset v4 (156 foto, 62/47/47) | `data/comvis_dataset_v4/` |
| Hasil eksperimen | `progress3_403030/results_v4_*/`, `results_external/`, `docs/DINOV2_RESULTS.md`, `progress3_403030/V4_RETRAINING.md` |
| Demo web (FastAPI + frontend statis) | `demo/` (lihat `demo/README.md`) |
| Laporan LaTeX | `docs/laporan_final/` |
| PPT final | `docs/PPT_Final_Kelompok15.pptx` |
| Catatan yang belum selesai | `docs/HANDOFF_FINAL_DELIVERABLES.md` |

## Menjalankan

```bash
python -m venv .venv && .venv/bin/pip install -r progress3_403030/requirements.txt transformers
# latih ulang dari dataset v4 (di mesin dengan GPU lebih cepat)
cd progress3_403030 && python run.py all --data ../data/comvis_dataset_v4 --output ../results_new
# DINOv2 frozen features
PYTHONPATH=. python dino_frozen.py train --data ../data/comvis_dataset_v4 --out results_new_dino --device cpu
```

Demo lokal dan deploy: `demo/README.md`. Dataset tidak memiliki ID botol, split bersifat acak per foto.
