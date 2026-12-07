"""Export existing primary DINO linear heads and verify cached prediction parity."""
from pathlib import Path
import argparse, json, sys, warnings
import joblib, numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'progress3_403030'))
from common import digest, save_json
from dino_linear import LinearHead
from dino_frozen import select


def export(folder):
    folder = Path(folder)
    cfg = json.loads((folder / 'selected_config.json').read_text())
    states, checked, largest = {}, 0, 0.
    serialized_versions = set()
    for name, c in cfg['models'].items():
        if (c['feature_set'], c['classifier']) != tuple(cfg['primary']):
            continue
        path = folder / c['model_path']
        if digest(path) != c['sha256']:
            raise ValueError('Classifier checksum mismatch')
        with warnings.catch_warnings(record=True) as notes:
            clf = joblib.load(path)
        serialized_versions.update(str(getattr(n.message, 'original_sklearn_version', 'unknown')) for n in notes)
        scaler, linear = clf.steps[0][1], clf.steps[1][1]
        state = {'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
                 'coef': linear.coef_.tolist(), 'intercept': linear.intercept_.tolist(),
                 'classes': linear.classes_.tolist(), 'coef_dtype': str(linear.coef_.dtype),
                 'source_checkpoint_sha256': c['sha256']}
        portable = LinearHead(state)
        for cache in [folder / 'cache' / f"{c['branch']}_val.npz",
                      folder / 'final_test' / f'{name}_test_features.npz']:
            if not cache.exists():
                continue
            z = select(np.load(cache, allow_pickle=False)['z'], c['feature_set'])
            np.testing.assert_array_equal(portable.predict(z), clf.predict(z))
            np.testing.assert_allclose(portable.predict_proba(z), clf.predict_proba(z), atol=1e-6, rtol=1e-6)
            checked += len(z)
            largest = max(largest, float(np.max(np.abs(portable.predict_proba(z) - clf.predict_proba(z)))))
        states[name] = state
    payload = {'selected_config_sha256': digest(folder / 'selected_config.json'), 'models': states}
    save_json(folder / 'portable_linear_heads.json', payload)
    receipt = {'predictions_checked': checked, 'labels_exact': True, 'probability_atol': 1e-6,
               'max_probability_difference': largest, 'refit': False,
               'original_pickle_sklearn_versions': sorted(serialized_versions),
               'reason': 'Avoid loading sklearn 1.9.1 DINO pickles in the sklearn 1.8 ML runtime',
               'portable_sha256': digest(folder / 'portable_linear_heads.json')}
    save_json(folder / 'portable_linear_verification.json', receipt)
    print(receipt)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True)
    export(p.parse_args().results)
