"""Retrain SVM/XGBoost with/without CLAHE-before-Canny. Train-only CV selection, val reported, test untouched.

PYTHONPATH=progress3_403030 .venv/bin/python tools/clahe_retrain.py --clip 2
"""
import sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'progress3_403030'))
p = argparse.ArgumentParser(); p.add_argument('--clip', type=float, default=2.0)
p.add_argument('--data', type=Path, default=ROOT/'data/comvis_dataset_v4')
p.add_argument('--out', type=Path, default=ROOT/'runs/v4_ml_comparison')
a = p.parse_args()
import ml
for name, clip in [('baseline', 0), (f'clahe_edge{a.clip:g}', a.clip)]:
    out = a.out / name
    if (out/'ml_selected_config.json').exists():
        raise FileExistsError(f'{out} already contains an experiment; choose a new --out')
    print('==', name, flush=True)
    ml.run_cv(a.data, out, preprocessing={'clahe_edge': clip})
