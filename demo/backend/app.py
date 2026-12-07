"""Inference API for the bottle quality-control demo.

Models are loaded once at start-up. Uploaded photos are processed in memory and
never written to disk. Run locally:

    uvicorn demo.backend.app:app --reload --port 8000
"""
from __future__ import annotations

import base64
import io
import os
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

try:  # HEIC photos from phones
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = Path(os.environ.get("CODE_DIR", ROOT / "progress3_403030"))
MODEL_DIR = Path(os.environ.get("MODEL_DIR", CODE_DIR / "results_v4_baseline"))
DINO_DIR = Path(os.environ.get("DINO_DIR", CODE_DIR / "results_v4_dino_v2s"))
MAX_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "15")) * 1024 * 1024
ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
PREVIEW_SIDE = 1024

sys.path.insert(0, str(CODE_DIR))
from common import CLASSES, digest, load_json, load_rgb  # noqa: E402
from features import extract, reference_apply  # noqa: E402
from ml import predict_model  # noqa: E402
from vision import letterbox, locate, prepare, preprocessing_config  # noqa: E402

# Shown in this order in the UI.
ML_MODELS = ["svm", "xgboost"]
LABELS = {
    "svm": "SVM (PCD + fitur manual)",
    "xgboost": "XGBoost (PCD + fitur manual)",
}


class Predictor:
    def __init__(self, model_dir: Path):
        import torch
        from deep_learning import choose_device, load_model, normalize, predict_tensor

        self.torch, self.normalize, self.predict_tensor = torch, normalize, predict_tensor
        self.device = choose_device("auto")
        self.lock = threading.Lock()  # torch/xgboost models are not guaranteed thread-safe
        ml_cfg = load_json(model_dir / "ml_selected_config.json")
        self.dataset = ml_cfg['dataset']
        dl_cfg = load_json(model_dir / "dl_selected_config.json")
        if ml_cfg['dataset'] != dl_cfg['dataset']:
            raise ValueError('ML and DL checkpoints use different datasets')
        self.preprocessing = preprocessing_config(ml_cfg.get('preprocessing'))
        if self.preprocessing != preprocessing_config(dl_cfg.get('preprocessing')):
            raise ValueError('ML and DL checkpoints use different preprocessing')
        self.size = dl_cfg["size"]
        self.ml = {}
        import joblib

        for name in ML_MODELS:
            c = ml_cfg["models"][name]
            path = model_dir / c["model_path"]
            if digest(path) != c["model_sha256"]:
                raise ValueError(f"{name}: checksum mismatch")
            self.ml[name] = (joblib.load(path), c)
        self.dl = {}
        for name in dl_cfg['selected_models']:
            model, c, _ = load_model(model_dir, name, self.device)
            self.dl[name] = (model, c)
        self.dl_selected = set(dl_cfg["selected_models"])
        self.dino = self._load_dino(DINO_DIR)

    def _load_dino(self, d: Path):
        """DINOv2 frozen backbone + class-token logistic regression (primary config of dino_frozen.py)."""
        if not (d / "selected_config.json").exists():
            return None
        import joblib
        from dino_frozen import embed, load_backbone, select

        cfg = load_json(d / "selected_config.json")
        if cfg['dataset'] != self.dataset or preprocessing_config(cfg.get('preprocessing')) != self.preprocessing:
            raise ValueError('DINO and ML/DL checkpoints use different datasets or preprocessing')
        backbone, weights, _ = load_backbone(cfg["model_id"], self.torch.device("cpu"))
        if weights != cfg["weights_sha256"]:
            raise ValueError("DINO backbone weights changed")
        portable_path = d / 'portable_linear_heads.json'
        portable = load_json(portable_path) if portable_path.exists() else None
        if portable and portable['selected_config_sha256'] != digest(d / 'selected_config.json'):
            raise ValueError('Portable DINO heads were exported from a different configuration')
        heads = {}
        for name, c in cfg["models"].items():
            if (c["feature_set"], c["classifier"]) != tuple(cfg["primary"]):
                continue
            path = d / c["model_path"]
            if digest(path) != c["sha256"]:
                raise ValueError(f"{name}: checksum mismatch")
            if portable:
                from dino_linear import LinearHead
                state = portable['models'][name]
                if state['source_checkpoint_sha256'] != c['sha256']:
                    raise ValueError('Portable DINO checkpoint identity mismatch')
                heads[name] = (LinearHead(state), c)
            else:
                heads[name] = (joblib.load(path), c)
        if len(heads) != 2 or {c['branch'] for _, c in heads.values()} != {'raw', 'pcd'}:
            raise ValueError('DINO must provide exactly one raw and one PCD primary classifier')
        return {"cfg": cfg, "backbone": backbone, "heads": heads, "embed": embed, "select": select}

    def predict(self, rgb: np.ndarray) -> dict:
        h, w = rgb.shape[:2]
        _, info, _ = locate(rgb, **self.preprocessing)
        found = bool(info["roi_found"]) and not info.get("fallback")
        bbox = None
        if found:
            x0, y0, x1, y1 = info["bbox"]
            bbox = {
                "x0": max(0.0, x0 / w), "y0": max(0.0, y0 / h),
                "x1": min(1.0, x1 / w), "y1": min(1.0, y1 / h),
            }
        detection = {
            "found": found,
            "reason": info.get("reason"),
            # cap_prior_axis_unknown: box is a guess from the cap position, not a measured outline
            "approximate": info.get("reason") == "cap_prior_axis_unknown",
            "bbox": bbox,
        }
        models = {}
        with self.lock:
            for name, (fitted, c) in self.ml.items():
                f, finfo, _ = extract(rgb, "roi", c["glcm_distance"], self.preprocessing)
                x = reference_apply(pd.DataFrame([f]), c["reference"])
                models[name] = {
                    "title": LABELS[name], "kind": "ml",
                    "label": str(predict_model(name, fitted, x)[0]),
                    "probabilities": None,
                }
            for name, (model, c) in self.dl.items():
                im = prepare(rgb, "roi", self.preprocessing)[0] if c["branch"] == "pcd" else rgb
                tensor = self.normalize(np.stack([letterbox(im, self.size)]))
                prob = self.predict_tensor(model, tensor, self.device)[0]
                models[name] = {
                    "title": "MobileNetV3, foto hasil PCD" if c['branch'] == 'pcd' else "MobileNetV3, foto mentah", "kind": "dl",
                    "label": CLASSES[int(prob.argmax())],
                    "probabilities": dict(zip(CLASSES, map(float, prob))),
                    "selected": name in self.dl_selected,
                }
            if self.dino:
                dn, cfg = self.dino, self.dino["cfg"]
                pre = preprocessing_config(cfg.get("preprocessing"))
                feats = {}
                for name, (clf, c) in dn["heads"].items():
                    b = c["branch"]
                    if b not in feats:
                        im = prepare(rgb, "roi", pre)[0] if b == "pcd" else rgb
                        tensor = self.normalize(np.stack([letterbox(im, cfg["size"])]))
                        feats[b] = dn["embed"](dn["backbone"], tensor, self.torch.device("cpu"), 1)
                    prob = clf.predict_proba(dn["select"](feats[b], c["feature_set"]))[0]
                    models[name] = {
                        "title": "DINOv2, foto hasil PCD" if b == "pcd" else "DINOv2, foto mentah", "kind": "dl",
                        "label": CLASSES[int(clf.classes_[int(prob.argmax())])],
                        "probabilities": {CLASSES[int(k)]: float(v) for k, v in zip(clf.classes_, prob)},
                        "selected": True,
                    }
        return {"image": {"width": w, "height": h}, "detection": detection, "models": models, "classes": CLASSES}


def preview_data_url(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


app = FastAPI(title="Aquviva bottle QC demo")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])
_predictor: Predictor | None = None


@app.on_event("startup")
def _load() -> None:
    global _predictor
    _predictor = Predictor(MODEL_DIR)


@app.get("/health")
def health() -> dict:
    return {"ok": _predictor is not None, "classes": CLASSES}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    if _predictor is None:
        raise HTTPException(503, "Model belum siap.")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"Foto terlalu besar (maksimal {MAX_BYTES // 1024 // 1024} MB).")
    try:
        # Same loader as training/evaluation: EXIF rotation, RGB, longest side 1024.
        rgb = load_rgb(io.BytesIO(data), 1024)
    except Exception:
        raise HTTPException(400, "File bukan gambar yang bisa dibaca (gunakan JPG, PNG, atau HEIC).")
    result = _predictor.predict(rgb)
    result["preview"] = preview_data_url(rgb)
    return result
