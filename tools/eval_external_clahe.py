"""Frozen evaluation of the CLAHE-retrained SVM/XGBoost on the external photos (no tuning).
Only the two ML rows are meaningful: DL models are the original ones and would see CLAHE crops they were not trained on.

PYTHONPATH=progress3_403030 MODEL_DIR=build/model_clahe .venv/bin/python tools/eval_external_clahe.py --photos data/new_photos --out results_external/new_photos_clahe
"""
import functools, runpy, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'progress3_403030')); sys.path.insert(0, str(ROOT))
import torch  # noqa: F401  (before xgboost)
import vision
vision.locate = functools.partial(vision.locate, clahe_edge=2.0)
import demo.backend.app as app
app.locate = vision.locate
sys.argv[0] = str(ROOT / 'tools/eval_external.py')
runpy.run_path(str(ROOT / 'tools/eval_external.py'), run_name='__main__')
