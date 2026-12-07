# Progress3 v3.3 — retained native head and RBF-SVM on split 40:30:30

No custom MLP was trained. CNN and native pretrained projection are frozen. All three classifier families use identical images, augmentation parents, and repeated TRAIN-CV folds.

Selected paired family from TRAIN CV: **native**. Selected models: head_native_raw, head_native_pcd.

## TRAIN-only selection CV

| family | branch | macro_f1_mean | macro_f1_std | accuracy_mean | accuracy_std |
| --- | --- | --- | --- | --- | --- |
| linear | raw | 0.6702 | 0.1428 | 0.6917 | 0.1238 |
| linear | pcd | 0.7245 | 0.1612 | 0.7417 | 0.1375 |
| native | raw | 0.7024 | 0.1610 | 0.7167 | 0.1375 |
| native | pcd | 0.7048 | 0.1759 | 0.7333 | 0.1484 |
| rbf | raw | 0.6437 | 0.1264 | 0.6500 | 0.1176 |
| rbf | pcd | 0.6648 | 0.1514 | 0.7000 | 0.1232 |

SD is variation across overlapping seed/fold scores, not a confidence interval. CV scores were used for tuning and are not unbiased nested-CV performance estimates.

## All final results

| model | split | n | accuracy | macro_f1 |
| --- | --- | --- | --- | --- |
| head_linear_pcd | test | 31 | 0.7742 | 0.7750 |
| head_linear_pcd | train | 40 | 1.0000 | 1.0000 |
| head_linear_pcd | val | 31 | 0.7419 | 0.7375 |
| head_linear_raw | test | 31 | 0.8065 | 0.8150 |
| head_linear_raw | train | 40 | 1.0000 | 1.0000 |
| head_linear_raw | val | 31 | 0.8387 | 0.8421 |
| head_native_pcd | test | 31 | 0.8387 | 0.8509 |
| head_native_pcd | train | 40 | 1.0000 | 1.0000 |
| head_native_pcd | val | 31 | 0.7419 | 0.7455 |
| head_native_raw | test | 31 | 0.7097 | 0.7282 |
| head_native_raw | train | 40 | 1.0000 | 1.0000 |
| head_native_raw | val | 31 | 0.8710 | 0.8702 |
| head_rbf_pcd | test | 31 | 0.7419 | 0.7431 |
| head_rbf_pcd | train | 40 | 1.0000 | 1.0000 |
| head_rbf_pcd | val | 31 | 0.7419 | 0.7354 |
| head_rbf_raw | test | 31 | 0.8387 | 0.8427 |
| head_rbf_raw | train | 40 | 1.0000 | 1.0000 |
| head_rbf_raw | val | 31 | 0.7097 | 0.7143 |

This is a 40:30:30 resplit of the same 102 previously used photos (40/31/31). The 31-photo test is not independent of prior experiments. Every test result here is exploratory. Highest test score does not replace the predeclared CV selection.

## Architectures

- Linear: pretrained frozen CNN → GAP 960 → dropout 0.2 → Linear(960,4); 3,844 trainable output parameters.
- Native: same frozen CNN → GAP 960 → actual frozen pretrained Linear(960,1280) → Hardswish → dropout 0.2 → new Linear(1280,4); 5,124 trainable output parameters.
- RBF: same CNN GAP 960 → fold-fitted StandardScaler → class-balanced RBF-SVM. Decision scores are not calibrated probabilities.

Native and linear train for a fixed 20 epochs by default, no heldout early stopping. Hyperparameters are shared across raw/PCD within each family and selected using the paired mean CV macro-F1. Final refit seed is fixed to 2026; seeds were not selected by their score.

Raw uses the full RGB image with letterbox. PCD uses the unchanged v3.1 heuristic bottle ROI/alignment before letterbox. Default input is 224×224, ImageNet-normalized. No CLAHE is added.

Checkpoint reload and image-vs-embedding equivalence: `verification.json`. Source/selection integrity: `search_plan.json`, `selection_lock.json`, `test_receipt.json`. Full source and dataset provenance are preserved.


## Descriptive follow-up analysis

![Matched CV and exploratory test](head_comparison.png)

CV-selected family remains **native**; no model is reselected using test. This does not establish that classifier capacity caused the prior errors.

- native / raw versus linear: CV macro-F1 delta +0.0322; exploratory test accuracy delta -0.0968; test macro-F1 delta -0.0868.
- rbf / raw versus linear: CV macro-F1 delta -0.0264; exploratory test accuracy delta +0.0323; test macro-F1 delta +0.0277.
- native / pcd versus linear: CV macro-F1 delta -0.0198; exploratory test accuracy delta +0.0645; test macro-F1 delta +0.0759.
- rbf / pcd versus linear: CV macro-F1 delta -0.0598; exploratory test accuracy delta -0.0323; test macro-F1 delta -0.0319.
See paired_cv_differences.csv for matched fold differences, oof_metrics_per_seed.csv for one-original-per-seed OOF summaries, and changed_predictions.csv / paired_prediction_changes.csv for errors fixed and introduced. Overlapping folds and previously tuned configurations do not provide an independent significance test.
