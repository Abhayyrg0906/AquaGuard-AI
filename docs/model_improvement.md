# AquaGuard AI - Phase 3: YOLOv8n Model Accuracy Improvement & Evaluation Report

This document summarizes the Phase 3 dataset audit, underwater augmentation engineering, controlled Experiment B training (**stopped early after 17 completed epochs**), side-by-side validation comparison against the 10-epoch baseline, and error analysis.

---

## 1. YOLO Dataset Audit Summary

Audited [`artifacts/yolo_dataset/dataset.yaml`](file:///c:/Projects/AquaGuard-AI/artifacts/yolo_dataset/dataset.yaml) directly via [`artifacts/evaluation/phase3_yolo_dataset_audit.json`](file:///c:/Projects/AquaGuard-AI/artifacts/evaluation/phase3_yolo_dataset_audit.json) and [`artifacts/evaluation/phase3_yolo_dataset_audit.md`](file:///c:/Projects/AquaGuard-AI/artifacts/evaluation/phase3_yolo_dataset_audit.md):

| Audit Metric | Train Split | Validation Split |
|---|---:|---:|
| **Images / Label Files** | 1,412 / 1,412 | 341 / 341 |
| **Missing / Orphan Labels** | 0 / 0 | 0 / 0 |
| **Corrupt Images / Empty Labels** | 0 / 0 | 0 / 0 |
| **Invalid Bounding Boxes** | 0 | 0 |
| **Total Boxes (Single Class `0: plastic`)** | 1,490 | 374 |
| **Resolutions** | `480x360`, `480x270` | `480x360`, `480x270` |
| **Within-Split MD5 Duplicates** | 0 | 0 |
| **Small / Medium / Large Boxes** | 343 / 526 / 621 | 84 / 131 / 159 |

### Key Leakage Finding
- **Cross-Split Byte Duplicates:** `0` exact MD5 duplicates.
- **Video-Sequence Overlap Risk:** `38` out of `41` unique validation video IDs (`vid_XXXXXX`) also appear in the `94` training video IDs (inherited from TrashCan 1.0's official split). Controlled model comparisons on this split remain valid, but generalization should always be cross-checked on external unseen scenes (such as `artifacts/sample_data/new_test.jpg`).

---

## 2. Experiment Methodology & Training Configuration

### Preserved Baseline (Experiment A)
- **Checkpoint:** `artifacts/training/baseline-10ep/weights/best.pt` (preserved completely untouched; `6,231,530` bytes)
- **Configuration:** `yolov8n.pt`, `epochs=10`, `imgsz=640`, `batch=8`, `device=cpu`, `deterministic=True`, `optimizer=auto`
- **Important Baseline Finding:** Ultralytics defaults to `close_mosaic=10`, which disabled mosaic augmentation across all 10 epochs of the original baseline.

### Experiment B (`experiment-B-30ep` — Stopped Early After 17 Epochs)
- **Target Run Configuration:** `yolov8n.pt`, target `epochs=30`, `imgsz=640`, `batch=8`, `device=cpu`, `seed=42`, `workers=4`, `deterministic=True`, `project="artifacts/training/experiments"`, `name="experiment-B-30ep"`.
- **Early Stop Status:** **Experiment B was intentionally stopped gracefully during Epoch 18 (after 17 completed epochs and full Epoch 17 validation)** due to CPU compute duration (~3 hours 41 minutes elapsed through Epoch 17 on an Intel Core i7-1185G7 CPU).
- **Saved Checkpoints:**
  - `artifacts/training/experiments/experiment-B-30ep/weights/best.pt` (`31,759,399` bytes, saved at Epoch 17, `epoch=16` zero-indexed, `best_fitness=0.55429`)
  - `artifacts/training/experiments/experiment-B-30ep/weights/last.pt` (`31,759,399` bytes, saved at Epoch 17)
- **Why Mosaic Took Effect Here:** Because target `epochs=30` with default `close_mosaic=10`, Epochs 1–17 all trained actively with `mosaic=1.0` augmentation enabled.

### Experiment B Training Progression (`results.csv`, Epochs 1–17)

| Epoch | Time (s) | Train Box / Cls / DFL Loss | Val Box / Cls / DFL Loss | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---:|---:|---|---|---:|---:|---:|---:|
| **1** | 617.19 | `1.3695 / 2.1075 / 1.3744` | `1.8200 / 2.0922 / 1.7637` | 0.5190 | 0.4144 | 0.4359 | 0.2396 |
| **5** | 3142.59 | `1.4278 / 1.4134 / 1.4174` | `1.5121 / 1.6205 / 1.5578` | 0.7036 | 0.5401 | 0.6084 | 0.3566 |
| **10** | 7770.89 | `1.2109 / 1.0994 / 1.2789` | `1.4905 / 1.4940 / 1.5330` | 0.7084 | 0.5522 | 0.6371 | 0.4046 |
| **14** | 11016.10 | `1.1188 / 0.9456 / 1.2350` | `1.2862 / 1.0895 / 1.3219` | 0.8442 | 0.6807 | 0.7998 | 0.5273 |
| **16** | 12652.20 | `1.0846 / 0.8839 / 1.1984` | `1.2700 / 1.0349 / 1.3487` | 0.7993 | **0.7032** | 0.7861 | 0.5181 |
| **17** | **13255.20** | `1.0571 / 0.8362 / 1.1915` | `1.2101 / 0.9841 / 1.2983` | **0.8617** | 0.6996 | **0.8191** | **0.5543** |

---

## 3. Underwater Image Augmentation Engineering (Ready for Experimentation)

Created [`ml_pipeline/augmentations.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/augmentations.py) and added backwards-compatible CLI flags (`--augment-preset underwater`, `--close-mosaic`, `--hsv-h`, `--hsv-s`, `--hsv-v`, `--cos-lr`) to [`ml_pipeline/train.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/train.py):
- **Photometric & Physical Transforms:** Brightness/contrast shifts (`0.85–1.15`), conservative HSV hue/saturation shifts (`±8` Hue, `0.80–1.25` Sat), mild `3x3` Gaussian defocus blur, subtle aquatic green-blue tinting (`0.05–0.15`), and conservative turbidity/haze simulation (`alpha <= 0.18`).
- **Ultralytics Preset (`get_ultralytics_underwater_hparams()`):** `hsv_h=0.02`, `hsv_s=0.5`, `hsv_v=0.4`, `mosaic=0.8`, `close_mosaic=5`, `cos_lr=True`, `mixup=0.0`.
- *Note:* An isolated 30-epoch augmentation training run and Experiment C (50-epoch run) were **not** executed due to CPU runtime limits and user instructions to pause after Experiment B comparison.

---

## 4. Controlled Validation Comparison (`ml_pipeline/phase3_compare.py`)

Both `baseline-10ep/weights/best.pt` and `experiment-B-30ep/weights/best.pt` were evaluated on the exact same 341 validation images (374 instances) with `imgsz=640`, `iou=0.7`, `device="cpu"` across both `rect=True` (default) and `rect=False` (square `640x640`).

### 4.1 Validation Metrics — Rectangular Mode (`rect=True`, Default `val()` Mode)

| Model | Completed Epochs | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Peak F1 Score |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (`baseline-10ep`)** | 10 | 0.8344 | 0.6765 | 0.7959 | 0.5492 | 0.75 @ `conf=0.461` |
| **Experiment B (`experiment-B-30ep`)** | 17 (stopped early) | **0.8595** | **0.6979** | **0.8191** | **0.5543** | **0.77 @ `conf=0.492`** |
| **Delta (Exp B − Baseline)** | +7 | **+0.0251** | **+0.0214** | **+0.0232** | **+0.0051** | **+0.02** |

### 4.2 Validation Metrics — Square Mode (`rect=False`, `640x640`)

| Model | Completed Epochs | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| **Baseline (`baseline-10ep`)** | 10 | 0.7267 | **0.7701** | 0.8035 | **0.5616** |
| **Experiment B (`experiment-B-30ep`)** | 17 (stopped early) | **0.8641** | 0.6952 | **0.8139** | 0.5568 |
| **Delta (Exp B − Baseline)** | +7 | **+0.1374** | -0.0749 | **+0.0104** | -0.0048 |

*Interpretation:* Across both evaluation modes, Experiment B achieves higher `mAP@0.5` (`+0.0232` in `rect=True`, `+0.0104` in `rect=False`) and higher Precision. In `rect=True` mode, Experiment B improves all four metrics simultaneously; in `rect=False` mode, the F1-optimal confidence threshold of the baseline drops lower on the PR curve (yielding higher recall `0.7701` at much lower precision `0.7267`).

---

## 5. Error Analysis (`conf=0.25`, `nms_iou=0.45`, `match_iou=0.50`, 341 Val Images)

| Error Analysis Metric | Baseline (`10ep`) | Experiment B (`17ep`) | Delta |
|---|---:|---:|---|
| **True Positives (TP)** | 279 | **287** | **+8 objects detected** |
| **Total Missed Objects (FN)** | 95 | **87** | **-8 missed (-8.4%)** |
| — Missed **Small** (`< 1%`) | 19 | **11** | **-8 (-42.1% fewer missed small objects)** |
| — Missed **Medium** (`1–5%`) | 32 | **29** | **-3** |
| — Missed **Large** (`> 5%`) | 44 | 47 | +3 |
| **False Positives (FP at `conf=0.25`)** | **89** | 120 | +31 false positives at `conf=0.25` |
| **Low-Confidence Detections (`< 0.40`)** | **60** | 69 | +9 |
| **Images Improved vs Regressed** | — | **28 improved / 20 regressed** | Net +8 images improved |

### Qualitative Failure Observations
1. **Small Underwater Fragment Recovery:** Experiment B successfully detected tiny translucent debris missed by the baseline (e.g., `vid_000030_frame0000008.jpg`, saved in `artifacts/evaluation/phase3_comparison/error_examples/improved_vid_000030_frame0000008.jpg`).
2. **Low-Confidence False Positives at `conf=0.25`:** Because `experiment-B-30ep` ran 17 epochs with mosaic augmentation and was evaluated at fixed `conf=0.25` (below its optimal F1 threshold of `0.492`), false positives on ROV hardware arms and seabed clutter rose from `89` to `120`. Using confidence `0.35–0.45` suppresses most of these extra false positives.
3. **Unseen Surface Scene Check (`artifacts/sample_data/new_test.jpg`):** Both models detected the plastic item cleanly (Baseline: `conf=0.8361`, Experiment B: `conf=0.6573`).

---

## 6. Generated Evaluation Graphs & Comparison Artifacts

All comparison curves and visual error overlays are stored under `artifacts/evaluation/phase3_comparison/`:
- **Summary JSON:** `comparison_summary.json`
- **Loss & Metric Progression (Epochs 1–17):** `experiment_B_loss_progression.png`
- **Baseline Curves (`rect=True` & `rect=False`):** `baseline_10ep_rect/` and `baseline_10ep_square/` (`confusion_matrix.png`, `confusion_matrix_normalized.png`, `BoxPR_curve.png`, `BoxF1_curve.png`, `BoxP_curve.png`, `BoxR_curve.png`)
- **Experiment B Curves (`rect=True` & `rect=False`):** `experiment_B_30ep_rect/` and `experiment_B_30ep_square/` (`confusion_matrix.png`, `confusion_matrix_normalized.png`, `BoxPR_curve.png`, `BoxF1_curve.png`, `BoxP_curve.png`, `BoxR_curve.png`)
- **Error Comparison Overlays:** `error_examples/improved_*.jpg` and `error_examples/regressed_*.jpg`

---

## 7. Limitations & Final Recommendation

### Remaining Limitations
1. **Early Termination at Epoch 17:** Experiment B was stopped at Epoch 17/30; mosaic augmentation had not yet entered the `close_mosaic=10` fine-tuning phase (Epochs 21–30) and the learning rate schedule had not decayed to its minimum (`lr = 0.000944` at Epoch 17 vs `0.000218` at final epoch in baseline).
2. **Unrun Experiments:** Experiment C (50 epochs) and a standalone underwater-augmentation training run were not executed on CPU due to ~5–8 hour per-run CPU duration.
3. **Dataset Video-Sequence Overlap:** 38 of 41 validation video sequences overlap with training sequences.
4. **False Positive Trade-off at Low Threshold (`0.25`):** Experiment B increases TP (`287` vs `279`) and cuts missed small objects by `42.1%`, but generates more low-confidence false positives (`120` vs `89`) at `conf=0.25`.

### Recommendation
- **Do NOT automatically overwrite `artifacts/training/baseline-10ep/weights/best.pt`.** Both checkpoints are preserved independently.
- **Candidate for Promotion (Pending Full 30-Epoch Completion or Threshold Tuning):** Experiment B (`experiment-B-30ep/weights/best.pt`) already demonstrates higher `mAP@0.5` (`0.8191` vs `0.7959` in `rect=True`; `0.8139` vs `0.8035` in `rect=False`), higher Peak F1 (`0.77` vs `0.75`), and significantly better small-object recall (`11` vs `19` missed small objects), even when stopped early at Epoch 17 with `31.7 MB` unstripped checkpoint size.
- **Recommended Next Action Before Phase 4:** Either resume Experiment B cleanly (`resume=True` on GPU or overnight from `last.pt` to finish Epochs 18–30 with `close_mosaic` stabilization), or review the comparison above before deciding whether to promote `experiment-B-30ep/weights/best.pt` or start Experiment C.
- **Follow-up (Phases 4–6):** Threshold calibration (`phase4_model_integration.md`) and a non-overlapping video-ID-grouped split (`artifacts/yolo_dataset_video_grouped/`, 0 shared video IDs) were completed in Phase 4 for future training; both checkpoints documented above remain trained on the original split (`artifacts/yolo_dataset/`).
- **Retraining Follow-Up (`grouped_yolov8n`, 10 Epochs):** A fresh `YOLOv8n` checkpoint trained from scratch on `artifacts/yolo_dataset_video_grouped/` (`1,402` train / `351` val, `0` shared video IDs) is documented in [docs/phase1_grouped_training.md](docs/phase1_grouped_training.md), yielding an unbiased unseen-video `mAP@0.5 = 0.4681` (`P = 0.5772`, `R = 0.5642`, `mAP@0.5:0.95 = 0.2768`) and exposing how original-split overlap inflated earlier validation numbers. Original Baseline remains the production default.
- **Phase 4 Comprehensive Evaluation & Robustness Audit:** Standardized cross-split provenance, `0.10–0.80` confidence threshold sweeps, object-size breakdown, and 8-transform underwater pixel robustness across all three checkpoints are documented in [docs/phase4_model_evaluation.md](docs/phase4_model_evaluation.md) (`artifacts/evaluation/phase4/`).
