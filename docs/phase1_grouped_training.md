# AquaGuard AI — Phase 1 (Retraining): Reliable YOLOv8n Training on Video-Grouped Split

**Date:** 2026-12-05  
**Scope:** Reproducible CPU training of a fresh single-class (`0: plastic`) YOLOv8n detector on the zero-leakage video-ID-grouped TrashCan split (`artifacts/yolo_dataset_video_grouped/`), honest evaluation against existing checkpoints with full provenance disclosure, and optional model registry integration (`grouped_yolov8n`).

---

## 1. Motivation & Grouped Dataset Verification

Prior TrashCan-derived models (`baseline` and `experiment_b`) were trained on `artifacts/yolo_dataset/`, where **38 of 41** validation ROV video sequences (`vid_XXXXXX`) also appear in the training split. To measure true generalization to **unseen video sequences**, a fresh model was trained from scratch (COCO-pretrained `yolov8n.pt`) on the non-overlapping split in [`artifacts/yolo_dataset_video_grouped/`](file:///c:/Projects/AquaGuard-AI/artifacts/yolo_dataset_video_grouped/dataset.yaml) without modifying the original dataset or existing checkpoints.

### Dataset Integrity Check (Verified Prior to Training)

| Split | Images | Bounding Boxes | Unique ROV Video IDs | Class Schema | Integrity Status |
|---|---:|---:|---:|---|---|
| **Train** (`images/train`) | 1,402 | 1,490 | 81 | `{0: 'plastic'}` | Valid (0 corrupt, 0 empty) |
| **Validation** (`images/val`) | 351 | 374 | 16 | `{0: 'plastic'}` | Valid (0 corrupt, 0 empty) |
| **Train / Val Overlap** | **0 shared hashes** | — | **0 shared video IDs** | Single class (`plastic`) | Zero video-level leakage |

---

## 2. Hardware & Reproducible Training Configuration

- **Host Environment:** `11th Gen Intel Core i7-1185G7 @ 3.00GHz` (`8` logical CPU cores), `31.39 GB` RAM, `cuda_available = False` (`device=cpu`).
- **Configuration File:** [`ml_pipeline/grouped_training_config.json`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/grouped_training_config.json)
- **Key Settings:** `model=yolov8n.pt`, `imgsz=640`, `batch=8`, `workers=2`, `seed=42`, `deterministic=True`, `patience=8`, `mosaic=0.0` (disabled 4-image mosaic on CPU for tractable ~9 min/epoch runtime while retaining scale/HSV/flip).

### Reproducible Training Command

```powershell
python -m ml_pipeline.train --data artifacts/yolo_dataset_video_grouped/dataset.yaml --model yolov8n.pt --epochs 10 --imgsz 640 --batch 8 --workers 2 --seed 42 --patience 8 --mosaic 0.0 --device cpu --project artifacts/training/experiments --name grouped-split-yolov8n
```

---

## 3. Pilot Verification & Full 10-Epoch Training Progression

### Step A — 2-Epoch Pilot (`grouped-split-pilot-2ep`)
- **Duration:** `18m 58s` (`536.5s / epoch` average).
- **Signal:** `val/cls_loss` dropped cleanly from `5.7562` (Epoch 1) to `2.6177` (Epoch 2), while `mAP@0.5` doubled from `0.1199` to `0.2397` (final `val()` `0.2385`), confirming data loading, gradients, and CPU memory stability (~90 min projected for 10 epochs).

### Step B — Full 10-Epoch Grouped Run (`grouped-split-yolov8n`)
- **Total Duration:** `1h 26m 37s` (all 10 epochs completed cleanly).
- **Checkpoints Saved:**
  - Best: [`artifacts/training/experiments/grouped-split-yolov8n/weights/best.pt`](file:///c:/Projects/AquaGuard-AI/artifacts/training/experiments/grouped-split-yolov8n/weights/best.pt) (`6,488,426` bytes)
  - Last: [`artifacts/training/experiments/grouped-split-yolov8n/weights/last.pt`](file:///c:/Projects/AquaGuard-AI/artifacts/training/experiments/grouped-split-yolov8n/weights/last.pt)

| Epoch | Elapsed (s) | Train Loss (Box / Cls / DFL) | Val Loss (Box / Cls / DFL) | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---:|---:|---|---|---:|---:|---:|---:|
| 1 | 536.38 | `1.3747 / 2.5971 / 1.4273` | `1.8699 / 2.7749 / 1.7489` | 0.3729 | 0.2380 | 0.1982 | 0.1117 |
| 2 | 1076.06 | `1.5343 / 1.8445 / 1.5924` | `1.9372 / 4.2017 / 1.6953` | 0.3051 | 0.4037 | 0.2238 | 0.1092 |
| 3 | 1617.44 | `1.4825 / 1.6643 / 1.5451` | `2.1806 / 2.4212 / 1.7237` | 0.3648 | 0.4225 | 0.2809 | 0.1195 |
| 4 | 2130.54 | `1.4713 / 1.5338 / 1.5154` | `2.0598 / 2.3160 / 1.7574` | 0.2896 | 0.4849 | 0.3069 | 0.1368 |
| 5 | 2684.40 | `1.3382 / 1.3229 / 1.4017` | `1.9101 / 2.9465 / 1.6516` | 0.3786 | 0.2379 | 0.2285 | 0.1264 |
| 6 | 3215.68 | `1.2360 / 1.1866 / 1.3407` | `1.8382 / 2.2584 / 1.5947` | 0.4959 | 0.4973 | 0.3668 | 0.1962 |
| 7 | 3751.55 | `1.1698 / 1.0574 / 1.2884` | `1.7310 / 2.1483 / 1.4889` | 0.3933 | 0.5481 | 0.3893 | 0.2249 |
| 8 | 4267.31 | `1.0753 / 0.9448 / 1.2354` | `1.6522 / 2.1898 / 1.4539` | 0.5214 | 0.5155 | 0.4003 | 0.2411 |
| 9 | 4705.73 | `0.9867 / 0.8384 / 1.1738` | `1.7110 / 2.1499 / 1.4792` | 0.4689 | 0.5348 | 0.4576 | 0.2719 |
| **10** | **5139.41** | `0.9256 / 0.7370 / 1.1336` | `1.6694 / 2.1543 / 1.4927` | **0.5773** | **0.5642** | **0.4685** | **0.2770** |

Final `metrics.json` validation (`val()`): Precision `0.5772`, Recall `0.5642`, mAP@0.5 `0.4681`, mAP@0.5:0.95 `0.2768`.

---

## 4. Grouped Validation Evaluation (`ml_pipeline/phase1_grouped_evaluate.py`)

All three checkpoints were evaluated identically on `artifacts/yolo_dataset_video_grouped/dataset.yaml` (`351` val images, `374` ground-truth boxes, `imgsz=640`, `rect=True`, `val_iou=0.7`, error analysis at `conf=0.25`, `nms_iou=0.45`, `match_iou=0.50`, CPU). Results are stored in [`artifacts/evaluation/grouped_split_comparison/grouped_comparison_summary.json`](file:///c:/Projects/AquaGuard-AI/artifacts/evaluation/grouped_split_comparison/grouped_comparison_summary.json).

> **CRITICAL NON-INDEPENDENCE DISCLOSURE:**  
> Cross-referencing `artifacts/yolo_dataset_video_grouped/images/val` against `artifacts/yolo_dataset/images/train` shows that **15 of 16 validation video IDs (`350 of 351` validation images)** were inside the original training split used by **Original Baseline** and **Experiment B**. Their high scores below reflect **training-set memorization / contamination** rather than unseen-video generalization. Only `grouped_yolov8n` (`0` shared video IDs) provides an unbiased, zero-leakage measurement on this split.

| Model | Provenance / Independence | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | TP / FP / FN | Small Obj Recall (`<1%`, n=147) | CPU Latency / FPS |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **Original Baseline** (`baseline-10ep`) | **Non-independent** (`350/351` images in orig train) | 0.9182 | 0.8663 | 0.9103 | 0.6255 | 329 / 53 / 45 | 0.9252 (`11` missed) | 39.35 ms / 25.41 FPS |
| **Experiment B** (`experiment-B-30ep`, 17 ep) | **Non-independent** (`350/351` images in orig train) | 0.8936 | 0.8312 | 0.9162 | 0.6055 | 329 / 94 / 45 | 0.9456 (`8` missed) | 45.48 ms / 21.99 FPS |
| **`grouped_yolov8n`** (`grouped-split-yolov8n`, 10 ep) | **Independent** (**0** shared video IDs) | **0.5772** | **0.5642** | **0.4681** | **0.2768** | **213 / 180 / 161** | **0.7483** (`37` missed) | **46.66 ms / 21.43 FPS** |

### Breakdown of `grouped_yolov8n` Missed Detections (FN = 161 at `conf=0.25`)
- **Small (`<1%` area):** `110 / 147` detected (`37` missed, `74.83%` recall).
- **Medium (`1–5%` area):** `84 / 126` detected (`42` missed, `66.67%` recall).
- **Large (`>5%` area):** `19 / 101` detected (`82` missed, `18.81%` recall) — large submerged debris items spanning broad low-contrast frames remain the hardest unseen-video generalization bottleneck after only 10 epochs without mosaic augmentation.

### Generated Evaluation Artifacts (`artifacts/evaluation/grouped_split_comparison/`)
- Summary JSON: `grouped_comparison_summary.json`
- Per-image predictions & error diagnostics: `baseline_per_image_predictions.json`, `experiment_b_per_image_predictions.json`, `grouped_yolov8n_per_image_predictions.json`
- Ultralytics confusion matrices, normalized confusion matrices, PR/F1/P/R curves, and batch prediction plots under `baseline/`, `experiment_b/`, and `grouped_yolov8n/`

---

## 5. Inference & Registry Integration (`ml_pipeline/config.py`)

Registered `grouped_yolov8n` cleanly in `MODEL_REGISTRY` (`ml_pipeline/config.py`, `is_default: False`) while **preserving `baseline` as the active production default**:
- **Aliases:** `grouped_yolov8n`, `grouped-yolov8n`, `grouped-split-yolov8n`, `grouped`.
- **Unseen Surface Scene Check (`artifacts/sample_data/new_test.jpg`, `conf=0.25`, `iou=0.45`, CPU):**
  - `baseline`: `1` detection (`[0.8361]`, `['large']`)
  - `experiment_b`: `1` detection (`[0.6573]`, `['large']`)
  - `grouped_yolov8n`: **`2` detections** (`[0.7562, 0.6963]`, `['large', 'small']`, `124.71 ms`)
- **Video Inference Check (`artifacts/sample_data/synthetic_test.mp4`, 30 frames @ `480x270`, H.264 `avc1` + faststart):**
  - `grouped_yolov8n`: `30/30` frames processed, `30` cumulative detections, avg inference `55.73 ms`, `16.92 FPS`, `324,458` bytes output MP4.
- **Registry Fix Included:** Updated `ml_pipeline/video_inference.py` so `process_video()` also accepts registry keys (`"baseline"`, `"experiment_b"`, `"grouped_yolov8n"`) directly in addition to file paths, matching `PlasticDetector`.

---

## 6. Key Findings, Limitations & Next Step

### Key Takeaways
1. **Leaked vs True Unseen-Video Generalization:** Original-split metrics (`0.7959–0.8191` mAP@0.5) substantially overestimate performance on unseen underwater video streams because 38/41 validation sequences appeared in training. Under strict zero-leakage splitting across 16 unseen validation videos, 10-epoch YOLOv8n achieves **mAP@0.5 = 0.4681** (`P = 0.5772`, `R = 0.5642`).
2. **Rising Learning Curve at Epoch 10:** Both validation `mAP@0.5` (`0.1982 -> 0.4685`) and `mAP@0.5:0.95` (`0.1117 -> 0.2770`) continued climbing steeply through Epoch 10, indicating under-training at a 10-epoch CPU budget.
3. **Model Selection Policy:** **Original Baseline remains default** for backwards compatibility and conservative false-positive behavior in live demos; `grouped_yolov8n` is available via dropdown and API `model_key=grouped_yolov8n` for transparent scientific benchmarking.

### Remaining Limitations
- Trained for only `10` epochs on CPU with `mosaic=0.0`, limiting recall on large low-contrast debris (`18.81%` large-object recall) and producing `180` false positives at `conf=0.25`.
- Still single-class (`0: plastic`) with no temporal frame-to-frame ID persistence across video frames.

### Recommended Next Step
Proceed to **Phase 2: Video Object Tracking** (multi-frame object tracking such as ByteTrack/SORT ID assignment, unique debris counting, and trajectory smoothing) to reduce single-frame flicker and false positives across video sequences. *(Not started in this phase.)*
