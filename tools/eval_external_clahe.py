"""Evaluate a matched CLAHE retraining run on external photos (no tuning).

MODEL_DIR=progress3_403030/results_v4_clahe python tools/eval_external_clahe.py --photos /path/new --out runs/external_clahe
"""
import os, runpy, sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'progress3_403030')); sys.path.insert(0, str(ROOT))
import torch  # noqa: F401  (before xgboost)
from vision import preprocessing_config
model_dir = Path(os.environ.get('MODEL_DIR', ROOT/'progress3_403030/results_v4_clahe'))
for name in ['ml', 'dl']:
    config = json.loads((model_dir/f'{name}_selected_config.json').read_text())
    if preprocessing_config(config.get('preprocessing'))['clahe_edge'] <= 0:
        raise ValueError('Use a full retraining run with saved CLAHE preprocessing for both ML and DL')
os.environ['MODEL_DIR'] = str(model_dir.resolve())
sys.argv[0] = str(ROOT / 'tools/eval_external.py')
runpy.run_path(str(ROOT / 'tools/eval_external.py'), run_name='__main__')
