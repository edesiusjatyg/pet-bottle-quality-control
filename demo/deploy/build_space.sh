#!/bin/sh
# MODEL_DIR selects a retraining run. Bundle output must be a new directory.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
exec "${PYTHON:-python3}" "$ROOT/demo/deploy/build_bundle.py" \
    --results "${MODEL_DIR:-$ROOT/progress3_403030/results_v4_baseline}" \
    --out "${BUNDLE_DIR:-$ROOT/build/hf_space}" \
    --dino "${DINO_RESULTS:-$ROOT/progress3_403030/results_v4_dino_v2s}"
