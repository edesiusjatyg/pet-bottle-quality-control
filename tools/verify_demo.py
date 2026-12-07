"""Compare HTTP uploads with saved validation predictions and CLI inference."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    os.environ['MODEL_DIR'] = str(a.results.resolve())
    os.environ['CODE_DIR'] = str(ROOT/'progress3_403030')
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT/'progress3_403030'))
    import numpy as np
    import pandas as pd
    from fastapi.testclient import TestClient
    from common import read_split, save_json, load_json
    from predict import predict as cli_predict
    from demo.backend.app import app

    config = load_json(a.results/'dl_selected_config.json')
    dino_dir = Path(os.environ.get('DINO_DIR', ROOT/'progress3_403030/results_v4_dino_v2s'))
    dino = {n: c for n, c in (load_json(dino_dir/'selected_config.json')['models'].items() if (dino_dir/'selected_config.json').exists() else [])
            if (c['feature_set'], c['classifier']) == ('cls', 'logreg')}
    names = ['svm', 'xgboost', *config['selected_models']]
    from dino_predict import load as load_dino_cli, predict as dino_cli_predict
    dino_cli_session = load_dino_cli(dino_dir) if dino else None
    expected = {name: pd.read_csv(a.results/f'{name}_val_predictions.csv').set_index('image_id')
                for name in names}
    expected.update({name: pd.read_csv(dino_dir/f'{name}_val_predictions.csv').set_index('image_id') for name in dino})
    rows = []
    with TestClient(app) as client:
        assert client.get('/health').json()['ok']
        assert client.post('/predict', files={'file': ('bad.jpg', b'not an image', 'image/jpeg')}).status_code == 400
        for photo in read_split(a.data, 'val').to_dict('records'):
            path = a.data/photo['image_path']
            response = client.post('/predict', files={'file': (path.name, path.read_bytes(), 'image/jpeg')})
            response.raise_for_status()
            payload = response.json()
            assert set(payload['models']) == set(names) | set(dino)
            cli = {}
            for name in names:
                cli.update(cli_predict(path, a.results, name, 'cpu'))
            if dino:
                cli.update(dino_cli_predict(path, dino_dir, dino_cli_session))
            for name in [*names, *dino]:
                actual = payload['models'][name]
                label = expected[name].loc[photo['image_id'], 'predicted_label']
                assert actual['label'] == label and cli[name]['label'] == label, (photo['image_id'], name)
                if name in dino:
                    np.testing.assert_allclose(list(actual['probabilities'].values()),
                                               list(cli[name]['probabilities'].values()), atol=1e-6)
                if actual['probabilities'] is not None and name not in dino:
                    np.testing.assert_allclose(list(actual['probabilities'].values()),
                                               list(cli[name]['softmax'].values()), atol=1e-7)
                rows.append({'image_id': photo['image_id'], 'model': name,
                             'label': actual['label'], 'http_cli_saved_match': True})
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out/'demo_validation_predictions.csv', index=False)
    save_json(a.out/'demo_verification.json', {'split': 'val', 'photos': len(rows)//(len(names)+len(dino)),
              'models': [*names, *dino], 'predictions_checked': len(rows), 'http_cli_saved_exact_labels': True,
              'http_cli_softmax_atol': 1e-7, 'invalid_upload_rejected': True, 'test_used': False})
    print(f'Verified {len(rows)} HTTP / CLI / saved predictions on validation photos')


if __name__ == '__main__':
    main()
