"""CLAHE-before-detection experiment: ROI IoU vs manual boxes (train/val only).

CODE_DIR=progress3_403030 PYTHONPATH=progress3_403030 .venv/bin/python tools/clahe_roi_experiment.py
"""
import sys, itertools, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'progress3_403030'))
from common import load_rgb
from vision import locate

data = ROOT / 'data/comvis_dataset_403030'
ann = pd.read_csv(ROOT / 'progress3_403030/manual_geometry_annotations.csv')
ann = ann[ann.bottle_x0.notna() & ann.split.isin(['train', 'val'])]
imgs = [(r, load_rgb(data / r['image_path'], 1024)) for r in ann.to_dict('records')]

def iou(gt, pr):
    gt = np.array(gt, float); pr = np.array(pr, float)
    wh = np.maximum(0, np.minimum(gt[2:], pr[2:]) - np.maximum(gt[:2], pr[:2])); i = wh.prod()
    u = np.prod(np.maximum(0, gt[2:] - gt[:2])) + np.prod(np.maximum(0, pr[2:] - pr[:2])) - i
    return i / max(1, u)

rows = []
configs = [('baseline', 0, 0, 8)] + [(f'edge{c}_t{t}', c, 0, t) for c in (1, 2, 3, 4) for t in (8, 16)] \
    + [(f'cap{c}', 0, c, 8) for c in (2, 3)] + [(f'both{c}', c, c, 8) for c in (2, 3)]
for name, ce, cc, t in configs:
    for r, rgb in imgs:
        _, info, _ = locate(rgb, ce, cc, t)
        gt = [r['bottle_x0'], r['bottle_y0'], r['bottle_x1'], r['bottle_y1']]
        rows.append(dict(config=name, image=r['source_filename'], split=r['split'], cls=r['class_name'],
                         found=info['roi_found'], axis=info['axis_found'], iou=iou(gt, info['bbox'])))
df = pd.DataFrame(rows)
out = ROOT / 'results_external/clahe_roi'; out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / 'per_image.csv', index=False)
g = df.groupby('config', sort=False).agg(mean_iou=('iou', 'mean'), median_iou=('iou', 'median'),
        iou_ge_50=('iou', lambda x: (x >= .5).mean()), iou_ge_75=('iou', lambda x: (x >= .75).mean()),
        axis_found=('axis', 'mean'), n=('iou', 'size')).round(3)
g.to_csv(out / 'summary.csv'); print(g.to_string())
base = df[df.config == 'baseline'].set_index('image').iou
for n in g.index[1:]:
    d = df[df.config == n].set_index('image').iou - base
    print(f'{n}: better {(d > .02).sum()}, worse {(d < -.02).sum()}, same {(d.abs() <= .02).sum()}')
