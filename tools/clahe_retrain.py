"""Retrain SVM/XGBoost with/without CLAHE-before-Canny. Train-only CV selection, val reported, test untouched.

PYTHONPATH=progress3_403030 .venv/bin/python tools/clahe_retrain.py --clip 2
"""
import sys, argparse, functools
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'progress3_403030'))
p = argparse.ArgumentParser(); p.add_argument('--clip', type=float, default=2.0); a = p.parse_args()
import vision, ml
for name, clip in [('baseline', 0), (f'clahe_edge{a.clip:g}', a.clip)]:
    vision.locate = functools.partial(vision.locate.__wrapped__ if hasattr(vision.locate, '__wrapped__') else vision.locate, clahe_edge=clip) if clip else vision.locate
    out = ROOT / 'results_external/clahe_ml' / name
    print('==', name, flush=True)
    ml.run_cv(ROOT / 'data/comvis_dataset_403030', out)
    if clip == 0:
        import importlib; importlib.reload(vision); importlib.reload(ml)
