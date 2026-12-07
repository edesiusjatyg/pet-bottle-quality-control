# Complete v4 experiment outputs

All 1,710 files from the seven `progress3_403030/results_v4_*` output directories
are stored in this repository as a split tar.xz archive. This includes trained
checkpoints, embeddings, predictions, trial CV, reports, confusion matrices,
Grad-CAM, logs and audit images. Dataset images and source code already live
in the repository and are not repeated inside this archive.

From the repository root, using Python 3.12 or newer:

```bash
python tools/restore_v4_results.py
python tools/restore_v4_results.py --verify-only
```

The restorer checks every part, the combined archive and all extracted files
against SHA-256. Existing changed output files cause a stop before copying.
Files are restored to their original relative paths.

`previews/` contains exact copies of key text outputs for browsing on GitHub.
Full outputs are in the archive. Repeated content is represented by internal
tar hardlinks; the restored bytes match the original experiment files.

Archive size: 57382044 bytes.

Combined archive SHA-256: `e5fb316c2d23a1d69d045b5749de1870a0e4292383507e8d8cc883359d5b2de7`.

See [the DINO handoff](../../docs/DINO_HANDOFF.md),
[CLAHE results](../../progress3_403030/V4_RETRAINING.md) and
[region experiment analysis](../../docs/V4_REGION_RESULTS.md).
