"""Lock the existing primary DINO configuration, then evaluate test once.

This never refits a classifier, searches parameters, or scores the ablations.
The v4 test is exploratory because its photographs were used in prior work.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import joblib
import numpy as np
import pandas as pd
from common import digest, identity, load_json, read_split, report_predictions, save_json
from deep_learning import choose_device, image_views
from dino_frozen import load_backbone, embed, select

HERE = Path(__file__).resolve().parent
SOURCES = ('common.py', 'vision.py', 'deep_learning.py', 'dino_frozen.py', 'dino_test.py')


def snapshot(root, out):
    cfg = load_json(out / 'selected_config.json')
    if cfg['dataset'] != identity(root):
        raise ValueError('Dataset differs from the trained DINO experiment')
    chosen = {n: c for n, c in cfg['models'].items()
              if (c['feature_set'], c['classifier']) == tuple(cfg['primary'])}
    if len(chosen) != 2 or {c['branch'] for c in chosen.values()} != {'raw', 'pcd'}:
        raise ValueError('Expected exactly two primary classifiers: raw and pcd')
    for c in chosen.values():
        path = (out / c['model_path']).resolve()
        if not path.is_relative_to(out.resolve()) or digest(path) != c['sha256']:
            raise ValueError('Primary classifier changed or path escapes results')
    return {'dataset': identity(root), 'selected_config_sha256': digest(out / 'selected_config.json'),
            'source_sha256': {p: digest(HERE / p) for p in SOURCES},
            'primary_models': chosen, 'weights_sha256': cfg['weights_sha256'],
            'selection': 'existing predeclared cls + logistic regression; no refit or reselection',
            'evaluation_status': 'exploratory, reused v4 photographs; not an independent test'}


def lock(root, out):
    root, out = Path(root), Path(out)
    path = out / 'final_test_lock.json'
    if path.exists():
        raise FileExistsError('Configuration is already locked')
    state = snapshot(root, out)
    state['locked_at_utc'] = datetime.now(timezone.utc).isoformat()
    save_json(path, state)
    return state


def check_lock(root, out):
    saved = load_json(out / 'final_test_lock.json')
    current = snapshot(root, out)
    if {k: v for k, v in saved.items() if k != 'locked_at_utc'} != current:
        raise ValueError('Locked configuration, code, dataset or checkpoint changed')
    return saved


def evaluate_test(root, out, device_request='cpu'):
    root, out = Path(root), Path(out)
    locked = check_lock(root, out)
    destination = out / 'final_test'
    if destination.exists():
        raise FileExistsError('Test evaluation already started; inspect saved receipt, do not rerun for tuning')
    cfg = load_json(out / 'selected_config.json')
    device = choose_device(device_request)
    backbone, weights, patch = load_backbone(cfg['model_id'], device)
    if weights != locked['weights_sha256'] or cfg['size'] % patch:
        raise ValueError('Backbone or patch geometry differs from locked configuration')
    # Only after all locks are checked do we read test membership and pixels.
    destination.mkdir()
    save_json(destination / 'started.json', {'at_utc': datetime.now(timezone.utc).isoformat(),
              'lock_sha256': digest(out / 'final_test_lock.json'), 'test_used_for_selection': False})
    frame = read_split(root, 'test')
    rows, predictions = [], {}
    for name, c in locked['primary_models'].items():
        x, y, parents, lineage = image_views(root, frame, c['branch'], cfg['size'], 0,
                                            cfg['augmentation_seed'], cfg['preprocessing'])
        z = embed(backbone, x, device)
        del x
        clf = joblib.load(out / c['model_path'])
        pred = clf.predict(select(z, c['feature_set']))
        # Reopen the checkpoint and replay without fitting it.
        np.testing.assert_array_equal(pred, joblib.load(out / c['model_path']).predict(select(z, c['feature_set'])))
        m = report_predictions(destination, name, 'test', frame, pred)
        lineage.to_csv(destination / f'{name}_test_lineage.csv', index=False)
        np.savez_compressed(destination / f'{name}_test_features.npz', z=z, y=y.numpy(), parents=parents)
        predictions[name] = pred
        rows.append({'model': name, 'n': m['n'], 'accuracy': m['accuracy'],
                     'macro_precision': float(np.mean([v['precision'] for v in m['per_class'].values()])),
                     'macro_recall': float(np.mean([v['recall'] for v in m['per_class'].values()])), 'macro_f1': m['macro_f1']})
    table = pd.DataFrame(rows)
    table.to_csv(destination / 'comparison_test.csv', index=False)
    save_json(destination / 'receipt.json', {'completed_at_utc': datetime.now(timezone.utc).isoformat(),
              'lock_sha256': digest(out / 'final_test_lock.json'), 'photos': len(frame),
              'models': list(predictions), 'predictions': len(frame) * len(predictions),
              'refit': False, 'test_used_for_selection': False, 'ablations_scored': False,
              'checkpoint_reload_exact': True, 'device': str(device), 'python': platform.python_version(),
              'scope': locked['evaluation_status'],
              'output_sha256': {p.name: digest(p) for p in sorted(destination.iterdir()) if p.is_file()}})
    print(table.to_string(index=False))
    return table


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['lock', 'test'])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    lock(args.data, args.out) if args.stage == 'lock' else evaluate_test(args.data, args.out, args.device)
