"""CLI inference using saved primary DINO heads and the training image pipeline."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from common import CLASSES, digest, load_json
from deep_learning import choose_device, image_views
from dino_frozen import load_backbone, embed, select
from dino_linear import LinearHead


def load(out):
    out = Path(out)
    cfg = load_json(out/'selected_config.json')
    portable = load_json(out/'portable_linear_heads.json')
    if portable['selected_config_sha256'] != digest(out/'selected_config.json'):
        raise ValueError('Portable configuration mismatch')
    device = choose_device('cpu')
    backbone, weights, _ = load_backbone(cfg['model_id'], device)
    if weights != cfg['weights_sha256']:
        raise ValueError('Backbone changed')
    heads = {}
    for name, state in portable['models'].items():
        c = cfg['models'][name]
        if state['source_checkpoint_sha256'] != c['sha256']:
            raise ValueError('Classifier changed')
        heads[name] = LinearHead(state)
    return cfg, backbone, device, heads


def predict(image, out, session=None):
    image = Path(image).resolve()
    cfg, backbone, device, heads = session or load(out)
    frame = pd.DataFrame([{'image_id': image.name, 'source_filename': image.name,
                           'image_path': image.name, 'class_id': 0}])
    result = {}
    for name, head in heads.items():
        c = cfg['models'][name]
        x, *_ = image_views(image.parent, frame, c['branch'], cfg['size'], 0,
                           cfg['augmentation_seed'], cfg['preprocessing'])
        z = select(embed(backbone, x, device, 1), c['feature_set'])
        prob = head.predict_proba(z)[0]
        result[name] = {'label': CLASSES[int(head.classes_[prob.argmax()])],
                        'probabilities': {CLASSES[int(k)]: float(v) for k, v in zip(head.classes_, prob)}}
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--results', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(predict(args.image, args.results), indent=2))
