"""Assemble the selected models and their preprocessing for a Docker Space."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / 'progress3_403030'
sys.path.insert(0, str(CODE))
from vision import preprocessing_config


def build(results, output, dino=None):
    results, output = Path(results).resolve(), Path(output).resolve()
    if output == ROOT or output in results.parents or output == results:
        raise ValueError('Bundle output must not contain the repository or source results')
    ml = json.loads((results/'ml_selected_config.json').read_text())
    dl = json.loads((results/'dl_selected_config.json').read_text())
    prep = preprocessing_config(ml.get('preprocessing'))
    if ml['dataset'] != dl['dataset'] or prep != preprocessing_config(dl.get('preprocessing')):
        raise ValueError('ML/DL dataset and preprocessing must match')
    names = dl['selected_models']
    if len(names) != 2 or {dl['models'][n]['branch'] for n in names} != {'raw', 'pcd'}:
        raise ValueError('Exactly one raw and one PCD DL model must be selected')
    artifacts = {}
    for name in ['svm', 'xgboost']:
        c = ml['models'][name]
        artifacts[c['model_path']] = c['model_sha256']
    for name in names:
        c = dl['models'][name]
        artifacts[c['model_path']] = c['sha256']
        if not c['full_state']:
            artifacts[dl['backbone_path']] = dl['backbone_sha256']
    for rel, sha in artifacts.items():
        source = (results/rel).resolve()
        if not source.is_relative_to(results):
            raise ValueError(f'Checkpoint path outside results: {rel}')
        if hashlib.sha256(source.read_bytes()).hexdigest() != sha:
            raise ValueError(f'Checkpoint checksum mismatch: {rel}')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='hf_bundle_', dir=output.parent))
    try:
        target = stage/'progress3_403030'
        (target/'results').mkdir(parents=True)
        for module in ['common', 'features', 'ml', 'vision', 'deep_learning', *(['dino_frozen', 'dino_linear'] if dino else [])]:
            shutil.copy2(CODE/f'{module}.py', target/f'{module}.py')
        for rel in ['ml_selected_config.json', 'dl_selected_config.json', *artifacts]:
            dest = target/'results'/rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(results/rel, dest)
        dino_models = []
        if dino:
            dino = Path(dino).resolve(); dc = json.loads((dino/'selected_config.json').read_text())
            if dc['dataset'] != ml['dataset'] or preprocessing_config(dc.get('preprocessing')) != prep:
                raise ValueError('DINO and ML/DL dataset and preprocessing must match')
            keep = {n: c for n, c in dc['models'].items() if (c['feature_set'], c['classifier']) == tuple(dc['primary'])}
            if len(keep) != 2 or {c['branch'] for c in keep.values()} != {'raw', 'pcd'}:
                raise ValueError('Exactly one raw and one PCD primary DINO classifier are required')
            for n, c in keep.items():
                if hashlib.sha256((dino/c['model_path']).read_bytes()).hexdigest() != c['sha256']:
                    raise ValueError(f'DINO checkpoint checksum mismatch: {n}')
                dest = target/'results_v4_dino_v2s'/c['model_path']; dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dino/c['model_path'], dest)
            dc['models'] = keep
            (target/'results_v4_dino_v2s'/'selected_config.json').write_text(json.dumps(dc, indent=2)+'\n')
            portable = dino/'portable_linear_heads.json'
            if portable.exists():
                payload = json.loads(portable.read_text())
                if payload['selected_config_sha256'] != hashlib.sha256((dino/'selected_config.json').read_bytes()).hexdigest():
                    raise ValueError('Portable DINO configuration mismatch')
                # The bundle contains only primary heads, so bind the portable
                # payload to the deliberately reduced deployment configuration.
                payload['selected_config_sha256'] = hashlib.sha256((target/'results_v4_dino_v2s'/'selected_config.json').read_bytes()).hexdigest()
                (target/'results_v4_dino_v2s'/'portable_linear_heads.json').write_text(json.dumps(payload,indent=2)+'\n')
            dino_models = list(keep)
        (stage/'demo/backend').mkdir(parents=True)
        shutil.copy2(ROOT/'demo/backend/app.py', stage/'demo/backend/app.py')
        for rel in ['demo/__init__.py', 'demo/backend/__init__.py']:
            (stage/rel).touch()
        for name in ['Dockerfile', 'requirements.txt']:
            shutil.copy2(ROOT/'demo/deploy'/name, stage/name)
        (stage/'README.md').write_text(
            '---\ntitle: Aquviva Bottle QC\nemoji: 🧴\ncolorFrom: green\ncolorTo: gray\n'
            'sdk: docker\napp_port: 7860\npinned: false\n---\n'
            'Inference API: `POST /predict`, `GET /health`.\n')
        manifest = {'dataset': ml['dataset'], 'preprocessing': prep,
                    'selected_models': ['svm', 'xgboost', *names, *dino_models], 'files': {}}
        for file in sorted(stage.rglob('*')):
            if file.is_file():
                manifest['files'][str(file.relative_to(stage))] = hashlib.sha256(file.read_bytes()).hexdigest()
        (stage/'BUNDLE_MANIFEST.json').write_text(json.dumps(manifest, indent=2)+'\n')
        if output.exists():
            raise FileExistsError(f'{output} exists; choose a fresh bundle output')
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=CODE/'results_v4_baseline')
    p.add_argument('--out', type=Path, default=ROOT/'build/hf_space')
    p.add_argument('--dino', type=Path, default=None, help='dino_frozen.py output folder to include')
    a = p.parse_args()
    manifest = build(a.results, a.out, a.dino)
    print(f'Built {a.out}: {", ".join(manifest["selected_models"])}')
