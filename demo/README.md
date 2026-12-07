# Demo lokal inspeksi botol Aquviva

Demo menampilkan enam model: SVM, XGBoost, MobileNetV3 raw/PCD, serta DINOv2 raw/PCD.
Default memakai hasil **v4 baseline, CLAHE off**, sama dengan laporan final.
Foto diproses di memori. Kotak menunjukkan perkiraan botol, bukan lokasi setiap cacat.
Skor probabilitas belum dikalibrasi. Suara terbanyak belum dievaluasi sebagai ensemble.

## Menjalankan lokal

1. Dari root repository, buat virtual environment Python 3.12.
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```
   Windows: `.venv\Scripts\activate`. Torch CPU mengunduh dependencies pada instalasi awal.
2. Instal dependencies inference yang cocok dengan checkpoint.
   ```bash
   python -m pip install -r demo/deploy/requirements.txt
   ```
3. Pulihkan hasil v4 yang disimpan dalam arsip repo.
   ```bash
   python tools/restore_v4_results.py
   ```
   DINO classifiers sudah ada di repo. Backbone `facebook/dinov2-small` diunduh otomatis
   saat pertama kali dijalankan, tanpa akun HF. Setelah tersimpan di cache, gunakan
   `HF_HUB_OFFLINE=1` bila perlu. Head DINO memakai format linear NumPy yang diverifikasi,
   sehingga inference tidak memuat pickle sklearn 1.9.1 ke runtime ML sklearn 1.8.
4. Jalankan backend di terminal pertama.
   ```bash
   python -m uvicorn demo.backend.app:app --port 8000
   ```
5. Jalankan frontend di terminal kedua dari root repository.
   ```bash
   python -m http.server 5173 --directory demo/frontend
   ```
6. Buka `http://localhost:5173`. Unggah JPG, PNG, atau HEIC, atau pilih foto contoh.
   `http://localhost:8000/health` menunjukkan status kesiapan model. Foto contoh berasal
   dari train dan dicatat di `demo/frontend/img/manifest.json`.

## Pemeriksaan

```bash
python tools/verify_demo.py --results progress3_403030/results_v4_baseline \
  --data data/comvis_dataset_v4 --out runs/demo_verification
python progress3_403030/dino_predict.py --results progress3_403030/results_v4_dino_v2s \
  --image /path/foto.jpg
```

Verifikasi terakhir mencakup 282 prediksi validation, enam model pada 47 foto,
serta parity HTTP/CLI/hasil tersimpan. Tidak ada tuning memakai test.

## Menyiapkan deployment, tanpa upload

```bash
sh demo/deploy/build_space.sh
```

Output baru ada di `build/hf_space`, dengan manifest SHA-256, enam model, source,
Dockerfile, dan requirements. ML/DL/DINO harus memakai dataset dan preprocessing
yang sama. `MODEL_DIR`, `DINO_RESULTS`, dan `BUNDLE_DIR` dapat mengubah lokasi sumber
serta output. Default sekarang v4, bukan hasil v3.3. Output harus belum ada.

Paket Python telah diuji secara terpisah. Docker image belum dibangun karena runtime
Docker tidak tersedia di lingkungan pengerjaan. Jalankan pemeriksaan ini saat Docker tersedia:

```bash
docker build -t aquviva-final build/hf_space
docker run --rm -p 7860:7860 aquviva-final
```

Deploy publik ditunda atas permintaan pemilik. Saat akun siap:

1. Buat Hugging Face Space dengan SDK Docker, lalu upload isi `build/hf_space`.
2. Tunggu build dan cek `<URL-Space>/health` serta upload satu foto.
3. Ganti `window.API_URL` di `demo/frontend/config.js` ke URL Space. Impor repo di Vercel,
   Root Directory `demo/frontend`, tanpa build command.
4. Set `ALLOWED_ORIGINS` di backend ke URL frontend. Perbarui tautan publik pada laporan/PPT
   setelah layanan benar-benar lolos uji. Jangan mengisi URL perkiraan sebagai layanan aktif.

## Catatan Mac

XGBoost memerlukan OpenMP, biasanya `brew install libomp`. Konflik dua runtime OpenMP
pada sebagian instalasi Mac perlu penyesuaian lokal, jangan otomatis mengganti library
sistem. Hasil benchmark laporan berasal dari Linux CPU, bukan jaminan latensi Mac atau Space.
