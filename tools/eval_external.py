"""Evaluate the four selected demo models on an external folder of new photos.

Labels come from the file-name prefix (labelhilang / labelmiring / normal / penyok),
the same convention as the original dataset. Nothing is tuned or refit here: the
photos are only run through the frozen models, exactly as the web demo does.

    .venv/bin/python tools/eval_external.py --photos data/new_photos --out results_external/new_photos_7892_7946
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# torch must be imported before xgboost/sklearn models are used (see memory note on libomp).
import torch  # noqa: F401,E402
from demo.backend.app import MODEL_DIR, Predictor  # noqa: E402
from common import CLASSES, load_rgb  # noqa: E402

PREFIX = {"labelhilang": "label_hilang", "labelmiring": "label_miring", "normal": "normal", "penyok": "penyok"}


def label_of(name: str) -> str | None:
    m = re.match(r"([a-z]+?)(?:_light)?\d+", name.lower())
    return PREFIX.get(m.group(1)) if m else None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((c - r) / d), float((c + r) / d)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--photos", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    files = sorted(p for p in Path(a.photos).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    rows, skipped = [], []
    pred = Predictor(MODEL_DIR)
    for p in files:
        truth = label_of(p.name)
        if truth is None:
            skipped.append(p.name)
            continue
        out = pred.predict(load_rgb(p, 1024))  # same loader as training and the demo
        row = {"file": p.name, "truth": truth, "bbox_found": out["detection"]["found"],
               "bbox_reason": out["detection"]["reason"]}
        for name, m in out["models"].items():
            row[name] = m["label"]
        rows.append(row)
    df = pd.DataFrame(rows)
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "predictions.csv", index=False)

    models = list(pred.ml) + list(pred.dl)
    metrics = {}
    for m in models:
        y, p = df["truth"], df[m]
        k = int((y == p).sum())
        lo, hi = wilson(k, len(df))
        prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=CLASSES, zero_division=0)
        metrics[m] = {
            "n": len(df), "correct": k, "accuracy": k / len(df), "accuracy_wilson95": [lo, hi],
            "macro_f1": float(f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)),
            "per_class": {c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(sup[i])}
                          for i, c in enumerate(CLASSES)},
            "confusion_matrix": confusion_matrix(y, p, labels=CLASSES).tolist(),
        }
    summary = {"photos": len(df), "skipped_unlabeled": skipped, "class_counts": df["truth"].value_counts().to_dict(),
               "bbox_found": int(df["bbox_found"].sum()), "bbox_reasons": df["bbox_reason"].value_counts().to_dict(),
               "class_order": CLASSES, "models": metrics}
    (outdir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4.2))
    for ax, m in zip(np.atleast_1d(axes), models):
        cm = np.array(metrics[m]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(4), CLASSES, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(4), CLASSES, fontsize=8)
        ax.set_title(f"{m}\nF1 {metrics[m]['macro_f1']:.2f}  acc {metrics[m]['accuracy']:.2f}", fontsize=9)
        ax.set_xlabel("prediksi")
        ax.set_ylabel("sebenarnya")
    fig.tight_layout()
    fig.savefig(outdir / "confusion_matrices.png", dpi=130)

    lines = ["# Evaluasi tambahan: foto baru", "",
             f"{len(df)} foto, dijalankan sekali pada model terkunci (tanpa tuning). Label dari awalan nama file.", "",
             "| Model | Macro-F1 | Akurasi | Interval 95% (Wilson) |", "|---|---:|---:|---|"]
    for m in models:
        x = metrics[m]
        lines.append(f"| {m} | {x['macro_f1']:.3f} | {x['accuracy']:.3f} ({x['correct']}/{x['n']}) | {x['accuracy_wilson95'][0]:.2f}–{x['accuracy_wilson95'][1]:.2f} |")
    lines += ["", f"Kotak botol ditemukan pada {summary['bbox_found']} dari {len(df)} foto.", ""]
    (outdir / "REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print("class counts:", summary["class_counts"], "skipped:", skipped)


if __name__ == "__main__":
    main()
