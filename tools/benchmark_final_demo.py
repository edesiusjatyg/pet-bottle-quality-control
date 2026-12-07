"""Measure warm six-model inference on validation images, excluding network and startup."""
from pathlib import Path
import argparse, json, os, platform, resource, sys, time
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'progress3_403030')]
from common import read_split, load_rgb, save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'docs/final_verification/benchmark')
    a = p.parse_args()
    os.environ['MODEL_DIR'] = str(ROOT / 'progress3_403030/results_v4_baseline')
    from demo.backend.app import Predictor, MODEL_DIR, DINO_DIR
    start = time.perf_counter()
    predictor = Predictor(MODEL_DIR)
    startup = time.perf_counter() - start
    root = ROOT / 'data/comvis_dataset_v4'
    frame = read_split(root, 'val').groupby('class_name', sort=True).head(3)
    images = [(r, load_rgb(root / r['image_path'], 1024)) for r in frame.to_dict('records')]
    for _, rgb in images[:2]:
        predictor.predict(rgb)
    rows = []
    for r, rgb in images:
        start = time.perf_counter()
        result = predictor.predict(rgb)
        elapsed = time.perf_counter() - start
        rows.append({'image_id': r['image_id'], 'class_name': r['class_name'],
                     'seconds': elapsed, 'models': len(result['models'])})
    durations = np.array([r['seconds'] for r in rows])
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out / 'timings.csv', index=False)
    from huggingface_hub import hf_hub_download
    dino_weights = Path(hf_hub_download('facebook/dinov2-small', 'model.safetensors'))
    files = {str(p.relative_to(ROOT)): p.stat().st_size for p in (MODEL_DIR/'models').glob('*') if p.is_file()}
    cfg = json.loads((MODEL_DIR/'dl_selected_config.json').read_text())
    selected = set(c['model_path'] for c in json.loads((MODEL_DIR/'ml_selected_config.json').read_text())['models'].values())
    selected.update(cfg['models'][n]['model_path'] for n in cfg['selected_models'])
    selected.add(cfg['backbone_path'])
    mobile_bytes = sum((MODEL_DIR/p).stat().st_size for p in selected)
    portable_bytes = (DINO_DIR/'portable_linear_heads.json').stat().st_size
    report = {'photos': len(rows), 'class_counts': frame.class_name.value_counts().to_dict(),
              'warmup_photos': 2, 'models_per_request': 6, 'device': 'cpu',
              'torch_threads': predictor.torch.get_num_threads(), 'cpu': platform.processor(),
              'platform': platform.platform(), 'python': platform.python_version(),
              'startup_seconds_cached_weights': startup, 'median_seconds': float(np.median(durations)),
              'p95_seconds': float(np.quantile(durations, .95)),
              'max_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              'selected_ml_mobile_checkpoint_bytes': mobile_bytes,
              'dino_backbone_bytes': dino_weights.stat().st_size, 'portable_dino_heads_bytes': portable_bytes,
              'scope': '12 validation originals, 3/class, sequential in-process warm inference for all six models, includes ROI and features; excludes upload, decode, preview encoding, frontend, download and cold start',
              'test_used': False}
    save_json(a.out/'benchmark.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
