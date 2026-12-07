# Demo web inspeksi botol Aquviva

Frontend statis (`demo/frontend/`) memanggil backend FastAPI (`demo/backend/app.py`).
Backend memuat empat model sekali saat start (SVM, XGBoost, MobileNetV3 Raw, MobileNetV3 PCD) dan
mengembalikan kelas tiap model, probabilitas DL, dan kotak botol. Foto diproses di memori, tidak disimpan.

## Jalankan lokal

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r progress3_403030/requirements.txt fastapi "uvicorn[standard]" python-multipart pillow-heif
# Mac: xgboost butuh OpenMP
brew install libomp
```

Mac: torch dan xgboost membawa `libomp` masing-masing dan bentrok (proses macet atau crash).
Arahkan `libomp` milik torch ke versi Homebrew:

```bash
ln -sf /opt/homebrew/opt/libomp/lib/libomp.dylib .venv/lib/python3.12/site-packages/torch/lib/libomp.dylib
```

Terminal 1 (backend):

```bash
CODE_DIR=progress3_403030 PYTHONPATH=progress3_403030 .venv/bin/uvicorn demo.backend.app:app --port 8000
```

Terminal 2 (frontend):

```bash
.venv/bin/python -m http.server 5173 --directory demo/frontend
```

Buka http://localhost:5173. `demo/frontend/config.js` menentukan alamat backend (default `http://localhost:8000`).

## Deploy

1. **Backend di Hugging Face Spaces (Docker, CPU gratis).**
   ```bash
   sh demo/deploy/build_space.sh        # hasil: build/hf_space (sekitar 24 MB)
   ```
   Buat Space baru (SDK: Docker), lalu unggah isi `build/hf_space/` ke Space itu
   (`hf upload <user>/<space> build/hf_space . --repo-type space`). Dua file `.pt` berukuran 12 MB,
   jadi unggah lewat `hf upload` (bukan `git push` biasa tanpa Xet/LFS).
   Setelah build selesai, `https://<user>-<space>.hf.space/health` harus menjawab `{"ok": true, ...}`.
2. **Frontend di Vercel.** Impor repo ini, set *Root Directory* ke `demo/frontend` (tanpa build command),
   lalu ubah `demo/frontend/config.js`:
   ```js
   window.API_URL = "https://<user>-<space>.hf.space";
   ```
3. (Opsional) Batasi CORS di Space: variabel `ALLOWED_ORIGINS=https://<proyek>.vercel.app`.

Space gratis tertidur bila lama tidak dipakai; permintaan pertama bisa memakan sampai 1 menit.
Versi library di `demo/deploy/requirements.txt` dikunci ke versi saat model disimpan
(scikit-learn 1.8.0), karena versi lain bisa menolak file `.joblib`.

## Evaluasi pada foto baru

```bash
CODE_DIR=progress3_403030 PYTHONPATH=progress3_403030 .venv/bin/python tools/eval_external.py \
  --photos data/new_photos --out results_external/new_photos_7892_7946
```
