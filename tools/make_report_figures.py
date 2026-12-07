"""Figures for docs/laporan_final (pipeline, samples, PCD steps, F1 chart)."""
import sys, shutil, json
from pathlib import Path
import numpy as np, cv2, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'progress3_403030'))
from common import load_rgb
from vision import locate, _clahe_l
OUT = ROOT / 'docs/laporan_final/figures'; OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / 'data/comvis_dataset_v4/images/val'
PICK = {'normal': 'normal/normal4809.jpg', 'penyok': 'penyok/penyok4863.jpg', 'label_miring': 'label_miring/labelmiring4823.jpg', 'label_hilang': 'label_hilang/labelhilang4848.jpg'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})

def first(cls):
    d = sorted((DATA / cls).glob('*.jpg'))
    return d

def photo(cls):
    p = DATA / PICK[cls]
    return p if p.exists() else first(cls)[0]

# 1 pipeline (three lanes)
fig, ax = plt.subplots(figsize=(7.2, 2.6)); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
def box(x, y, wd, txt, c):
    ax.add_patch(FancyBboxPatch((x, y), wd, 9, boxstyle='round,pad=0.3', fc=c, ec='#555', lw=.8)); ax.text(x + wd / 2, y + 4.5, txt, ha='center', va='center', fontsize=6.5)
def arrow(x0, y0, x1, y1): ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', color='#333', lw=.9))
box(1, 15, 13, 'Bottle image\niPhone, UB', '#e8eef7')
box(20, 28, 21, 'PCD, EXIF, resize, HSV cap,\nCanny, ROI and axis', '#dff3e3')
box(47, 28, 14, 'Handcrafted features\n64 features', '#fdf1d6'); box(68, 28, 13, 'SVM, XGBoost', '#fde0dc')
box(47, 15, 14, 'Upright ROI\nletterbox 224', '#dff3e3'); box(68, 15, 13, 'MobileNetV3,\nDINOv2 PCD', '#fde0dc')
box(20, 2, 21, 'Raw image\nletterbox 224', '#dff3e3'); box(68, 2, 13, 'MobileNetV3,\nDINOv2 raw', '#fde0dc')
box(87, 15, 12, 'Evaluation\nand web demo', '#e8eef7')
arrow(14.5, 21, 20, 32); arrow(14.5, 17, 20, 6.5); arrow(36, 27.5, 49, 24.5)
arrow(41.5, 32.5, 47, 32.5); arrow(61.5, 32.5, 68, 32.5); arrow(61.5, 19.5, 68, 19.5); arrow(41.5, 6.5, 68, 6.5)
arrow(81.5, 32.5, 90, 24.5); arrow(81.5, 19.5, 87, 19.5); arrow(81.5, 6.5, 90, 15)
fig.savefig(OUT / 'pipeline.png', dpi=220, bbox_inches='tight'); plt.close(fig)

# 2 samples
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.6))
for ax, c in zip(axs, PICK):
    ax.imshow(load_rgb(photo(c), 512)); ax.set_title(c.replace('_', ' '), fontsize=8); ax.axis('off')
fig.tight_layout(); fig.savefig(OUT / 'samples.png', dpi=200); plt.close(fig)

# 3 PCD steps
rgb = load_rgb(photo('normal'), 1024); h, w_ = rgb.shape[:2]
_, info, _ = locate(rgb); _, info_c, _ = locate(rgb, clahe_edge=2.0)
def canny(img): return cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (3, 3), 0), 30, 100)
from vision import prepare
roi = prepare(rgb, 'roi')[0]
fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.4))
axs[0].imshow(rgb); axs[0].set_title('Raw', fontsize=8)
axs[1].imshow(canny(rgb), cmap='gray'); axs[1].set_title('Canny', fontsize=8)
axs[2].imshow(canny(_clahe_l(rgb, 2.0)), cmap='gray'); axs[2].set_title('CLAHE, Canny', fontsize=8)
axs[3].imshow(rgb); x0, y0, x1, y1 = info['bbox']; axs[3].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='lime', lw=1.5))
cx, cy, cw, chh = info['cap']; axs[3].add_patch(plt.Rectangle((cx, cy), cw, chh, fill=False, ec='cyan', lw=1.2)); axs[3].set_title('Cap, bounding box', fontsize=8)
axs[4].imshow(roi); axs[4].set_title('Upright ROI', fontsize=8)
for a in axs: a.axis('off')
fig.tight_layout(); fig.savefig(OUT / 'pcd_steps.png', dpi=200); plt.close(fig)

# 4 val macro-F1 chart
names = ['SVM', 'XGBoost', 'MobileNetV3\nRaw', 'MobileNetV3\nPCD', 'DINOv2\nRaw', 'DINOv2\nPCD']
measurements=json.loads((ROOT/'docs/final_verification/final_metrics.json').read_text())
vals = [m['macro_f1'] for m in measurements if m['split']=='val']
colors = ['#9aa5b1', '#9aa5b1', '#6baed6', '#2171b5', '#fdae6b', '#e6550d']
fig, ax = plt.subplots(figsize=(3.4, 2.3)); b = ax.barh(range(6), vals, color=colors)
for i, v in enumerate(vals): ax.text(v + .015, i, f'{v:.2f}', va='center', fontsize=7)
ax.set_yticks(range(6)); ax.set_yticklabels([n.replace('\n',' ') for n in names], fontsize=7)
ax.invert_yaxis(); ax.set_xlim(0,1.12); ax.set_xlabel('Validation macro-F1',fontsize=8); ax.spines[['top','right']].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / 'val_f1.png', dpi=220); plt.close(fig)

# 5 copied artifacts
R = ROOT / 'progress3_403030'
shutil.copy2(R / 'results_v4_dino_v2s/dino_cls_logreg_pcd_val_confusion.png', OUT / 'cm_dino_pcd_val.png')
shutil.copy2(R / 'results_v4_baseline/dl_pcd_frozen_lr003_val_confusion.png', OUT / 'cm_mobilenet_pcd_val.png')
# The demo screenshot comes from a real upload to the running six-model API.
# Do not overwrite it with the old screenshot of an empty results panel.
shutil.copy2(R / 'results_v4_dino_v2s/final_test/dino_cls_logreg_pcd_test_confusion.png', OUT / 'cm_dino_pcd_test.png')
print('ok', sorted(p.name for p in OUT.iterdir()))
