#!/bin/sh
# Assemble a minimal, self-contained folder to push to a Hugging Face Space.
# Usage: sh demo/deploy/build_space.sh   ->   build/hf_space/
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT="$ROOT/build/hf_space"
SRC="$ROOT/progress3_403030"
rm -rf "$OUT"
mkdir -p "$OUT/progress3_403030/results/models" "$OUT/demo/backend"

cp "$ROOT/demo/deploy/Dockerfile" "$ROOT/demo/deploy/requirements.txt" "$OUT/"
cp "$ROOT/demo/backend/app.py" "$OUT/demo/backend/"
touch "$OUT/demo/__init__.py" "$OUT/demo/backend/__init__.py"

# Only the modules the backend imports, plus the 4 selected checkpoints and their configs.
for f in common features ml vision deep_learning; do cp "$SRC/$f.py" "$OUT/progress3_403030/"; done
for f in ml_selected_config.json dl_selected_config.json; do cp "$SRC/results/$f" "$OUT/progress3_403030/results/"; done
for f in svm.joblib xgboost.joblib dl_raw_partial.pt dl_pcd_partial.pt; do cp "$SRC/results/models/$f" "$OUT/progress3_403030/results/models/"; done

cat > "$OUT/README.md" <<'EOT'
---
title: Aquviva Bottle QC
emoji: 🧴
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---
Inference API for the Aquviva bottle quality-control demo. `POST /predict` with a photo; `GET /health`.
EOT
du -sh "$OUT"
echo "Built $OUT"
