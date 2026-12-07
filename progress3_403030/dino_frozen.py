"""Frozen DINO(v2/v3) features + small classifier, train-only CV, validation reported.

Same data protocol as head_comparison.py: 62 train parents, parent-safe augmentation
(5 copies, augmentation seed 2026), 5-fold CV x seeds 2026/42/7, macro-F1. Raw (full image,
letterboxed) and ROI/PCD (old cap-anchored ROI, CLAHE off) branches. The backbone is never
trained. Test is not touched by this module.

    python dino_frozen.py train  --data ../data/comvis_dataset_v4 --out results_v4_dino_v2s
    python dino_frozen.py verify --data ../data/comvis_dataset_v4 --out results_v4_dino_v2s

Primary pre-declared configuration: class token + logistic regression. Class+mean-patch and
RBF-SVM are ablations; everything is reported, nothing is chosen on validation.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import CLASSES, read_split, identity, digest, save_json, load_json, metrics, report_predictions
from deep_learning import image_views, choose_device
from vision import preprocessing_config

HERE = Path(__file__).resolve().parent
BRANCHES = ['raw', 'pcd']
FEATURE_SETS = ['cls', 'cls_mean']
GRIDS = {'logreg': [{'C': c} for c in [.01, .1, 1., 10., 100.]],
         'svm': [{'C': c, 'gamma': 'scale'} for c in [.1, 1., 10.]]}
PRIMARY = ('cls', 'logreg')
DEFAULT_MODEL = 'facebook/dinov2-small'


def load_backbone(model_id, device):
    from transformers import AutoModel
    from huggingface_hub import hf_hub_download
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    try:
        weights = digest(hf_hub_download(model_id, 'model.safetensors'))
    except Exception:  # sharded or local model: fall back to a tensor digest
        h = __import__('hashlib').sha256()
        for k, v in sorted(model.state_dict().items()):
            h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
        weights = h.hexdigest()
    patch = int(getattr(model.config, 'patch_size', 14))
    return model, weights, patch


def embed(model, x, device, batch=16):
    """x: normalized (N,3,H,W). Returns (N, 2*dim): [cls | mean patch tokens]. eval + inference_mode."""
    out = []
    with torch.inference_mode():
        for ids in torch.arange(len(x)).split(batch):
            h = model(pixel_values=x[ids].to(device)).last_hidden_state
            n_reg = getattr(model.config, 'num_register_tokens', 0)
            out.append(torch.cat([h[:, 0], h[:, 1 + n_reg:].mean(1)], 1).cpu())
    return torch.cat(out).numpy()


def select(z, feature_set):
    d = z.shape[1] // 2
    return z[:, :d] if feature_set == 'cls' else z


def new_clf(kind, params, seed=2026):
    if kind == 'logreg':
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=5000, random_state=seed, **params))
    return make_pipeline(StandardScaler(), SVC(kernel='rbf', class_weight='balanced', break_ties=True, random_state=seed, **params))


def cache_features(root, frame, branch, split, out, model, weights, model_id, device, size, copies, seed, preprocessing):
    path = out / 'cache' / f'{branch}_{split}.npz'; path.parent.mkdir(exist_ok=True, parents=True)
    key = {'dataset': identity(root), 'image_ids': frame.image_id.tolist(), 'branch': branch, 'size': size, 'copies': copies,
           'augmentation_seed': seed, 'preprocessing': preprocessing, 'model_id': model_id, 'weights_sha256': weights,
           'source_sha256': {p: digest(HERE / p) for p in ['common.py', 'vision.py', 'deep_learning.py', 'dino_frozen.py']}}
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            if json.loads(str(d['key'].item())) != key:
                raise ValueError('Cache provenance changed; choose a new output directory')
            return d['z'].copy(), d['y'].copy(), d['parents'].copy(), d['aug'].copy()
    x, y, parents, lineage = image_views(root, frame, branch, size, copies, seed, preprocessing)
    z = embed(model, x, device); del x
    lineage.to_csv(out / f'{branch}_{split}_augmentation_lineage.csv', index=False)
    aug = lineage.augmentation_index.to_numpy()
    np.savez_compressed(path, z=z, y=y.numpy(), parents=parents, aug=aug, key=np.array(json.dumps(key, sort_keys=True)))
    return z, y.numpy(), parents, aug


def view_indices(parents, aug, fit, held):
    ti = np.flatnonzero(np.isin(parents, fit)); vi = np.flatnonzero(np.isin(parents, held) & (aug == 0))
    if set(parents[ti]) & set(parents[vi]):
        raise ValueError('Augmented parent overlaps fit and heldout')
    return ti, vi


def cv_splits(frame, folds, seeds):
    for seed in seeds:
        for fold, (fit, held) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(frame, frame.class_id)):
            yield seed, fold, fit, held


def train(root, out, model_id=DEFAULT_MODEL, device_request='auto', folds=5, seeds=(2026, 42, 7), copies=5, size=224, aug_seed=2026):
    root, out = Path(root), Path(out)
    if (out / 'selected_config.json').exists():
        raise ValueError('Output already contains an experiment; use a fresh directory')
    out.mkdir(parents=True, exist_ok=True); device = choose_device(device_request)
    model, weights, patch = load_backbone(model_id, device)
    if size % patch:
        raise ValueError(f'size {size} is not a multiple of patch size {patch}')
    pre = preprocessing_config(None)
    frame = read_split(root, 'train'); seeds = list(seeds)
    plan = {'dataset': identity(root), 'model_id': model_id, 'weights_sha256': weights, 'patch_size': patch, 'size': size,
            'preprocessing': pre, 'branches': BRANCHES, 'feature_sets': FEATURE_SETS, 'grids': GRIDS, 'primary': list(PRIMARY),
            'folds': folds, 'cv_seeds': seeds, 'copies': copies, 'augmentation_seed': aug_seed,
            'selection': 'per (feature_set, classifier): hyperparameter with the highest mean TRAIN-CV macro-F1 over raw+pcd, all seeds/folds; ties -> accuracy, then declaration order',
            'validation_used_for_selection': False, 'test_used': False, 'backbone_trained': False, 'device': str(device),
            'torch': torch.__version__}
    save_json(out / 'search_plan.json', plan)
    data = {}
    for b in BRANCHES:
        print('caching features', b, flush=True)
        data[b] = cache_features(root, frame, b, 'train', out, model, weights, model_id, device, size, copies, aug_seed, pre)
    rows = []; pred_rows = []
    for fs in FEATURE_SETS:
        for kind, grid in GRIDS.items():
            for cand, params in enumerate(grid):
                for b in BRANCHES:
                    z, y, parents, aug = data[b]; v = select(z, fs)
                    for seed, fold, fit, held in cv_splits(frame, folds, seeds):
                        ti, vi = view_indices(parents, aug, fit, held)
                        clf = new_clf(kind, params, seed + fold).fit(v[ti], y[ti]); pred = clf.predict(v[vi])
                        m = metrics(y[vi], pred)
                        rows.append({'feature_set': fs, 'classifier': kind, 'candidate': cand, 'branch': b, 'seed': seed, 'fold': fold,
                                     'parameters': json.dumps(params), 'macro_f1': m['macro_f1'], 'accuracy': m['accuracy']})
                        pred_rows.extend({'feature_set': fs, 'classifier': kind, 'candidate': cand, 'branch': b, 'seed': seed, 'fold': fold,
                                          'image_id': frame.iloc[int(parents[i])].image_id, 'true_id': int(t), 'predicted_id': int(p)}
                                         for i, t, p in zip(vi, y[vi], pred))
        print('CV done', fs, flush=True)
    table = pd.DataFrame(rows); table.to_csv(out / 'cv_trials.csv', index=False)
    pd.DataFrame(pred_rows).to_csv(out / 'cv_predictions_all.csv', index=False)
    means = table.groupby(['feature_set', 'classifier', 'candidate', 'parameters'], sort=False)[['macro_f1', 'accuracy']].mean().reset_index()
    means.to_csv(out / 'paired_candidate_scores.csv', index=False)
    per_branch = table.groupby(['feature_set', 'classifier', 'candidate', 'branch'])[['macro_f1', 'accuracy']].agg(['mean', 'std']).reset_index()
    per_branch.columns = ['_'.join(c).rstrip('_') for c in per_branch.columns]; per_branch.to_csv(out / 'cv_by_branch.csv', index=False)
    config = {'dataset': identity(root), 'model_id': model_id, 'weights_sha256': weights, 'size': size, 'preprocessing': pre,
              'augmentation_seed': aug_seed, 'primary': list(PRIMARY), 'models': {}}
    (out / 'models').mkdir(exist_ok=True)
    for fs in FEATURE_SETS:
        for kind in GRIDS:
            c = means[(means.feature_set == fs) & (means.classifier == kind)].sort_values(['macro_f1', 'accuracy', 'candidate'], ascending=[False, False, True], kind='stable').iloc[0]
            params = json.loads(c.parameters)
            for b in BRANCHES:
                z, y, parents, aug = data[b]; name = f'dino_{fs}_{kind}_{b}'
                clf = new_clf(kind, params, 2026).fit(select(z, fs), y); p = out / 'models' / f'{name}.joblib'; joblib.dump(clf, p)
                config['models'][name] = {'feature_set': fs, 'classifier': kind, 'branch': b, 'parameters': params, 'model_path': f'models/{name}.joblib',
                                          'sha256': digest(p), 'train_cv_macro_f1_pair_mean': float(c.macro_f1)}
                report_predictions(out, name, 'train', frame, clf.predict(select(z[aug == 0], fs)))
    save_json(out / 'selected_config.json', config)
    evaluate(root, out, 'val', model, device)
    return config


def evaluate(root, out, split, model=None, device=None):
    root, out = Path(root), Path(out); cfg = load_json(out / 'selected_config.json')
    if cfg['dataset'] != identity(root):
        raise ValueError('Dataset changed')
    if split == 'test':
        raise ValueError('Test evaluation is intentionally not implemented in this module')
    device = device or choose_device('auto')
    if model is None:
        model, weights, _ = load_backbone(cfg['model_id'], device)
        if weights != cfg['weights_sha256']:
            raise ValueError('Backbone weights changed')
    frame = read_split(root, split); zs = {}
    for b in BRANCHES:
        zs[b] = cache_features(root, frame, b, split, out, model, cfg['weights_sha256'], cfg['model_id'], device, cfg['size'], 0, cfg['augmentation_seed'], cfg['preprocessing'])[0]
    rows = []
    for name, c in cfg['models'].items():
        p = out / c['model_path']
        if digest(p) != c['sha256']:
            raise ValueError('Model checksum mismatch')
        clf = joblib.load(p); pred = clf.predict(select(zs[c['branch']], c['feature_set']))
        m = report_predictions(out, name, split, frame, pred)
        rows.append({'model': name, 'split': split, 'n': m['n'], 'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'], 'primary': (c['feature_set'], c['classifier']) == tuple(cfg['primary'])})
    pd.DataFrame(rows).to_csv(out / f'comparison_{split}.csv', index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def verify(root, out):
    """Parity: features recomputed one image at a time must match the batched cache; reloaded classifiers must reproduce predictions."""
    root, out = Path(root), Path(out); cfg = load_json(out / 'selected_config.json'); device = choose_device('cpu')
    model, weights, _ = load_backbone(cfg['model_id'], device)
    frame = read_split(root, 'val'); report = {}
    for b in BRANCHES:
        cached = np.load(out / 'cache' / f'{b}_val.npz', allow_pickle=False)['z']; worst = 0.
        for i in [0, len(frame) // 2, len(frame) - 1]:
            x, *_ = image_views(root, frame.iloc[[i]].reset_index(drop=True), b, cfg['size'], 0, cfg['augmentation_seed'], cfg['preprocessing'])
            worst = max(worst, float(np.abs(embed(model, x, device, 1) - cached[i]).max()))
        report[f'{b}_max_abs_feature_diff'] = worst
    for name, c in cfg['models'].items():
        z = np.load(out / 'cache' / f"{c['branch']}_val.npz", allow_pickle=False)['z']
        saved = pd.read_csv(out / f'{name}_val_predictions.csv').predicted_label.to_numpy()
        pred = np.array(CLASSES)[joblib.load(out / c['model_path']).predict(select(z, c['feature_set'])).astype(int)]
        report[f'{name}_prediction_mismatch'] = int((pred != saved).sum())
    save_json(out / 'verify.json', report); print(json.dumps(report, indent=1))
    if any(k.endswith('mismatch') and v for k, v in report.items()) or any(v > 1e-3 for k, v in report.items() if 'diff' in k):
        sys.exit('parity check FAILED')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['train', 'verify']); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--model', default=DEFAULT_MODEL); ap.add_argument('--device', default='auto')
    a = ap.parse_args()
    train(a.data, a.out, a.model, a.device) if a.stage == 'train' else verify(a.data, a.out)
