"""Merge the progress-3 v3.3 dataset (102 photos) with the new photos (7892-7946) and
re-split everything with the same recipe as progress3_403030/prepare_403030.py
(stratified random per photo, 40:30:30, seed 2026; no bottle IDs).

    .venv/bin/python tools/build_dataset_v4.py --new data/new_photos --out data/comvis_dataset_v4
"""
import argparse, hashlib, re, shutil, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, cv2
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'progress3_403030'))
from common import load_rgb
from vision import letterbox
import prepare_403030

PREFIX = {'labelhilang': ('label_hilang', 0), 'labelmiring': ('label_miring', 1), 'normal': ('normal', 2), 'penyok': ('penyok', 3)}

def dhash(rgb):
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return f'{int("".join("1" if b else "0" for b in bits), 2):016x}'

def main(old, new, out, seed):
    old, new, out = Path(old), Path(new), Path(out)
    stage = Path(tempfile.mkdtemp(prefix='v4stage_'))
    shutil.copytree(old, stage, dirs_exist_ok=True)
    meta = pd.read_csv(old / 'metadata.csv', dtype=str)
    class_id = meta.drop_duplicates('class_name').set_index('class_name').class_id.to_dict()
    rows = []
    for f in sorted(new.glob('*.jpg'), key=lambda p: p.name):
        m = re.match(r'([a-z]+?)\d+', f.name.lower())
        cls = PREFIX[m.group(1)][0]
        with Image.open(f) as im:
            sw, sh = im.size; exif = im.getexif().get(274, 1)
        rgb = load_rgb(f, 1024)
        img_rel = Path('images/new') / cls / f.name
        dl_rel = Path('dl224/new') / cls / (f.stem + '.png')
        for rel in (img_rel, dl_rel): (stage / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(stage / img_rel, quality=98)
        Image.fromarray(letterbox(rgb, 224)).save(stage / dl_rel)
        small = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (256, 256), interpolation=cv2.INTER_AREA)
        sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        rows.append(dict(
            image_id='img_new_' + hashlib.sha256(f.read_bytes()).hexdigest()[:24], source_filename=f.name,
            class_name=cls, class_id=class_id[cls], label_source='filename_prefix', photo_number=re.search(r'\d+', f.name).group(),
            source_size_bytes=str(f.stat().st_size), source_sha256=sha(f),
            pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(), source_stored_width=str(sw), source_stored_height=str(sh),
            exif_orientation=str(exif), oriented_width=str(rgb.shape[1]), oriented_height=str(rgb.shape[0]),
            brightness_mean_256=f'{small.mean():.3f}', laplacian_variance_256=f'{cv2.Laplacian(small, cv2.CV_64F).var():.3f}',
            dhash=dhash(rgb), qc_status='decoded_ok', split='new', original_path=str(Path('originals/new') / cls / f.name),
            image_path=str(img_rel), dl224_path=str(dl_rel), prepared_width=str(rgb.shape[1]), prepared_height=str(rgb.shape[0]),
            prepared_sha256=sha(stage / img_rel), dl224_sha256=sha(stage / dl_rel)))
    merged = pd.concat([meta, pd.DataFrame(rows)], ignore_index=True)
    assert not merged.image_id.duplicated().any()
    dup = merged[merged.pixel_sha256.duplicated(keep=False)]
    assert dup.empty, dup[['source_filename']]
    merged.to_csv(stage / 'metadata.csv', index=False)
    frame = prepare_403030.build(stage, out, seed)
    shutil.rmtree(stage)
    return frame

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old', default=str(ROOT / 'data/comvis_dataset_403030')); p.add_argument('--new', required=True)
    p.add_argument('--out', required=True); p.add_argument('--seed', type=int, default=2026)
    a = p.parse_args(); main(a.old, a.new, a.out, a.seed)
