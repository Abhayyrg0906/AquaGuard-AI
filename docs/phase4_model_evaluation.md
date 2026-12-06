# AquaGuard AI — Phase 4: Comprehensive Model Evaluation & Robustness Analysis

**Date:** 2026-12-06  
**Scope:** Reproducible multi-split evaluation, provenance and data-leakage auditing, 10-point confidence threshold sweeps (`0.10–0.80`), object-size & error analysis, controlled underwater pixel robustness stress testing, ByteTrack video benchmarking, and dashboard integration across all three existing YOLOv8n checkpoints (`baseline`, `experiment_b`, `grouped_yolov8n`).

---

## 1. Environment & Checkpoint Verification

- **Host Environment:** Python `3.14.7`, `Windows-11-10.0.26300-SP0`, `Intel64 Family 6 Model 140 Stepping 1` (`11th Gen Intel Core i7-1185G7 @ 3.00GHz`, `8` logical cores), CPU-only (`device=cpu`).
- **Evaluation Protocol:** `imgsz=640`, `rect=True` (`val_iou=0.70` for Ultralytics `.val()`), standardized single-pass detection cache (`conf_min=0.10`, `nms_iou=0.45`, `match_iou=0.50`, 1 warmup image), geometric size buckets (`small`: `rel_area < 0.01`, `medium`: `0.01 <= rel_area <= 0.05`, `large`: `rel_area > 0.05`).

| Registry Key | Checkpoint Relative Path (Original Untouched) | Size (Bytes) | SHA-256 Digest | Epochs | Default |
|---|---|---:|---|---:|---|
| `baseline` | `artifacts/training/baseline-10ep/weights/best.pt` | `6,231,530` | `7dbd5b44c0157ba3c280c02172d66e7c61d6d1209404aafe3698ae28e770e5cc` | 10 | **Yes** |
| `experiment_b` | `artifacts/training/experiments/experiment-B-30ep/weights/best.pt` | `31,759,399` | `8a6f88974ad09d90443c1ed7455845da2cfef5cf72acec45999951e6df726f66` | 17/30 | No |
| `grouped_yolov8n` | `artifacts/training/experiments/grouped-split-yolov8n/weights/best.pt` | `6,488,426` | `d945b00e15acbb72caaf7de57caf34589a8fb19d47774b02cafee12ea4819e78` | 10 | No |

---

## 2. Dataset Provenance, Contamination Matrix & Independent Holdout Audit

Auditing `artifacts/yolo_dataset/`, `artifacts/yolo_dataset_video_grouped/`, `artifacts/dataset/`, and `artifacts/prepared_dataset/` confirms **1,753 total plastic images** across **97 unique ROV video IDs (`vid_XXXXXX`)**:

| Validation Split | Val Images / Videos | Overlap vs `original_train` (`baseline`, `experiment_b`) | Overlap vs `grouped_train` (`grouped_yolov8n`) | Independence Conclusion |
|---|---:|---|---|---|
| **Original Val** (`artifacts/yolo_dataset/images/val`) | `341` / `41` | **38 of 41 videos** (`330` of `341` images, 96.8%) | **32 of 41 videos** (`261` of `341` images, 76.5%) | Contaminated for **all 3** models |
| **Grouped Val** (`artifacts/yolo_dataset_video_grouped/images/val`) | `351` / `16` | **15 of 16 videos** (`350` of `351` images, 99.7%) | **0 of 16 videos** (`0` of `351` images, **0.0%**) | **Independent ONLY for `grouped_yolov8n`** |

### Common Independent Holdout Availability
Taking the union `original_train ∪ grouped_train` covers **96 of 97** unique TrashCan ROV videos. Only **1 video (`vid_000130`, `1` single image)** was unseen during training of all three models. **Therefore, no statistically adequate common independent holdout exists inside the local TrashCan dataset.** Per strict scientific protocol, no artificial holdout was manufactured, and **external unseen underwater video footage is required for a fair three-model comparison.**

---

## 3. Standardized Evaluation Results (Strictly Separated by Split)

> **Cache Provenance:** Ultralytics `.val()` (`rect=True`, `iou=0.70`) metrics were reused from verified JSONs (`phase3_comparison/comparison_summary.json` for `baseline`/`experiment_b` on `original_val`, and `grouped_split_comparison/grouped_comparison_summary.json` on `grouped_val`), and computed fresh for `grouped_yolov8n` on `original_val` (`artifacts/evaluation/phase4/ultralytics_val/original_val_grouped_yolov8n`). All per-image `conf=0.25` metrics, sweeps, and size breakdowns were computed fresh by [`ml_pipeline/phase4_evaluate.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/phase4_evaluate.py).

### 3.1 Original Validation Split (`341` Images, `374` GT Objects) — *Contaminated for All 3 Models*

| Model | Indep? | `.val()` P | `.val()` R | `.val()` mAP@0.5 | `.val()` mAP@0.5:0.95 | `conf=0.25` TP / FP / FN | `conf=0.25` F1 | Peak F1 (@ Conf) | CPU Image Speed |
|---|---|---:|---:|---:|---:|---|---:|---|---:|
| `baseline` | No (`330/341`) | 0.8344 | 0.6765 | 0.7959 | 0.5492 | 279 / 89 / 95 | 0.7520 | 0.7552 (`0.30`) | 16.12 FPS (62.04 ms) |
| `experiment_b` | No (`330/341`) | 0.8595 | 0.6979 | 0.8191 | 0.5543 | 287 / 120 / 87 | 0.7350 | 0.7713 (`0.50`) | 14.37 FPS (69.57 ms) |
| `grouped_yolov8n` | No (`261/341`) | 0.8517 | 0.7968 | 0.8207 | 0.6133 | 304 / 77 / 70 | 0.8053 | 0.8098 (`0.30`) | 13.86 FPS (72.15 ms) |

### 3.2 Grouped Validation Split (`351` Images, `16` Videos, `374` GT Objects) — *Independent Only for `grouped_yolov8n`*

| Model | Indep? | `.val()` P | `.val()` R | `.val()` mAP@0.5 | `.val()` mAP@0.5:0.95 | `conf=0.25` TP / FP / FN | `conf=0.25` F1 | Peak F1 (@ Conf) | CPU Image Speed |
|---|---|---:|---:|---:|---:|---|---:|---|---:|
| **`grouped_yolov8n`** | **Yes (`0/351`)** | **0.5772** | **0.5642** | **0.4681** | **0.2768** | **213 / 180 / 161** | **0.5554** | **0.5563 (`0.30`)** | 15.39 FPS (64.98 ms) |
| `baseline` | No (`350/351` seen) | *0.9182* | *0.8663* | *0.9103* | *0.6255* | *329 / 53 / 45* | *0.8704* | *0.8774 (`0.30`)* | 14.95 FPS (66.89 ms) |
| `experiment_b` | No (`350/351` seen) | *0.8936* | *0.8312* | *0.9162* | *0.6055* | *329 / 94 / 45* | *0.8256* | *0.8563 (`0.50`)* | 14.94 FPS (66.92 ms) |

> Because `grouped_yolov8n` has zero sequence overlap on `grouped_val` (`0.4681` mAP@0.5) while scoring `0.8207` mAP@0.5 on `original_val` (76.5% contaminated), both splits together demonstrate clearly that TrashCan frame overlap inflates apparent validation mAP by **~0.35–0.44 points**.

---

## 4. Confidence Threshold Sweep (`0.10 – 0.80`)

Evaluated identically across 10 thresholds (`phase4_threshold_sweep.csv` and `plots/confidence_curves_grouped_val.png`):

| Threshold | `grouped_yolov8n` (`grouped_val` Indep) P / R / F1 (FP / FN) | `baseline` (`original_val`*) Peak Reference | `experiment_b` (`original_val`*) Peak Reference |
|---:|---|---|---|
| `0.10` | 0.4498 / 0.6230 / 0.5224 (`285` FP / `141` FN) | 0.5942 / 0.8182 / 0.6884 (`209` FP) | 0.5320 / 0.8235 / 0.6464 (`271` FP) |
| `0.25` | 0.5420 / 0.5695 / 0.5554 (`180` FP / `161` FN) | 0.7582 / 0.7460 / 0.7520 (`89` FP) | 0.7052 / 0.7674 / 0.7350 (`120` FP) |
| `0.30` | **0.5647 / 0.5481 / 0.5563** (`158` FP / `169` FN) | **0.7918 / 0.7219 / 0.7552** (`71` FP) | — |
| `0.40` | 0.5957 / 0.5160 / 0.5530 (`131` FP / `181` FN) | 0.8344 / 0.6872 / 0.7537 (`51` FP) | 0.7929 / 0.7166 / 0.7528 (`70` FP) |
| `0.50` | 0.6044 / 0.4412 / 0.5100 (`108` FP / `209` FN) | — | **0.8539 / 0.7032 / 0.7713** (`45` FP) |
| `0.80` | 0.6814 / 0.2059 / 0.3162 (`36` FP / `297` FN) | 0.9635 / 0.3529 / 0.5166 (`5` FP) | 0.9930 / 0.3770 / 0.5465 (`1` FP) |

**Operating-Point Takeaway:** Production default remains `0.25`. Raising `experiment_b` to `0.50` maximizes its validation F1 (`0.7713`), while `grouped_yolov8n` peaks near `0.30` (`F1 = 0.5563`) on unseen videos.

---

## 5. Object Size Breakdown & Error Analysis (`conf=0.25`, `match_iou=0.50`)

False positives are assigned to size buckets using predicted box relative area; recall/FN use ground-truth relative area (`phase4_size_analysis.csv`, representative overlays saved under `artifacts/evaluation/phase4/error_examples/`):

| Split & Model | Small (`<1%`) P / R (TP/FP/FN) | Medium (`1–5%`) P / R (TP/FP/FN) | Large (`>5%`) P / R (TP/FP/FN) | Key Error Pattern |
|---|---|---|---|---|
| `grouped_val` — **`grouped_yolov8n`** (Indep) | **0.7534 / 0.7483** (110/36/37) | 0.4375 / 0.6667 (84/108/42) | 0.3455 / **0.1881** (19/36/82) | Misses `82/101` large low-contrast debris items; `108` medium FPs |
| `original_val` — `baseline` (*) | 0.7738 / 0.7738 (65/19/19) | 0.7734 / 0.7557 (99/29/32) | 0.7372 / 0.7233 (115/41/44) | Balanced across sizes on familiar sequences |
| `original_val` — `experiment_b` (*) | 0.7087 / **0.8690** (73/30/11) | 0.7286 / 0.7786 (102/38/29) | 0.6829 / 0.7044 (112/52/47) | Higher small-object recall, more `conf=0.25` FPs |

---

## 6. Underwater Image Robustness Stress Testing

Executed on an identical `60`-image deterministic subset of `grouped_val` (`seed=42`, `conf=0.25`, `nms_iou=0.45`, `match_iou=0.50`) across Clean baseline + 8 pixel-only transforms × 2 severities (`mild`, `severe`, saved in `phase4_robustness_results.csv`, `plots/robustness_f1_comparison.png`, and `robustness_previews/`):

| Perturbation (Severe Level) | `baseline` F1 (Δ vs Clean `0.8769`) | `experiment_b` F1 (Δ vs Clean `0.8369`) | `grouped_yolov8n` F1 (Δ vs Clean `0.5970`) |
|---|---:|---:|---:|
| `reduced_brightness` (`0.40x`) | 0.8819 (+0.0050) | 0.8594 (+0.0225) | 0.5775 (-0.0195) |
| `increased_brightness` (`1.60x`) | 0.8550 (-0.0219) | 0.8143 (-0.0226) | 0.5581 (-0.0389) |
| `reduced_contrast` (`0.35`) | 0.6780 (-0.1989) | **0.7742 (-0.0627)** | 0.3788 (-0.2182) |
| `gaussian_noise` (`σ=26`) | **0.2353 (-0.6416)** | **0.2385 (-0.5984)** | **0.0811 (-0.5159)** |
| `motion_blur` (`k=11`) | 0.7719 (-0.1050) | 0.6555 (-0.1814) | 0.5000 (-0.0970) |
| `gaussian_blur` (`k=9, σ=2.6`) | 0.7222 (-0.1547) | 0.5872 (-0.2497) | 0.2970 (-0.3000) |
| `color_distortion` (R `0.48x`) | 0.8361 (-0.0408) | 0.7442 (-0.0927) | 0.4648 (-0.1322) |
| `haze` (`α=0.48`) | 0.7667 (-0.1102) | **0.8031 (-0.0338)** | **0.5496 (-0.0474)** |

**Key Robustness Observations:**
- All three models suffer severe degradation under high **Gaussian sensor noise** (`F1` drops `51.6–64.2 pp`), strong **Gaussian defocus blur**, and severe **contrast reduction**.
- `experiment_b` (trained with active mosaic/HSV) shows smaller sensitivity drops under severe haze (`-0.0338`) and severe contrast drop (`-0.0627`), though clean-image values still reflect `grouped_val` training overlap.
- Synthetic pixel perturbations test controlled visual sensitivity only and do not replicate true refractive underwater optics or 3D turbidity plumes.

---

## 7. Video Inference & ByteTrack Operational Evaluation

Evaluated identically on `artifacts/sample_data/synthetic_test.mp4` (`30` frames @ `480×270`, `conf=0.25`, `iou=0.45`, CPU) using `phase2_tracking_benchmark.json` / `phase4_video_benchmark.csv`:
- **Steady-State ByteTrack Throughput:** `baseline` (`12.09 FPS`, `82.69 ms/frame`, tracking overhead `1.838 ms`), `experiment_b` (`9.18 FPS`, `108.98 ms/frame`, overhead `1.887 ms`), `grouped_yolov8n` (`11.64 FPS`, `85.89 ms/frame`, overhead `1.735 ms`).
- **Operational Tracking Output:** All three models tracked `1` unique persistent object (`30` frame detections, `3.0s` track duration). Cold-start `baseline` measured `1.43 FPS` (`700.83 ms/frame`, `88.02 MB` peak traced Python allocation) vs steady-state `3.20–3.44 MB`.
- **Tracking Metrics Caveat:** Because no ground-truth multi-object tracking labels exist in this clip, IDF1/MOTA/HOTA are **not** computed; `track_id` counts represent operational tracker identities only.

---

## 8. Production Recommendation & Limitations

- **Production Default Decision:** **Keep `baseline` (`artifacts/training/baseline-10ep/weights/best.pt`) as the production default (`conf=0.25`, `iou=0.45`).**
- **Rationale:** Neither `experiment_b` (early-stopped, elevated FP rate at `0.25`) nor `grouped_yolov8n` (`mAP@0.5 = 0.4681` on unseen sequences due to 10-epoch CPU budget without mosaic) justifies replacing the default checkpoint without an **external, genuinely unseen underwater validation dataset** covering all three models fairly.
- **Exports Generated (`artifacts/evaluation/phase4/`):** `phase4_evaluation_summary.json`, `phase4_model_comparison.csv`, `phase4_threshold_sweep.csv`, `phase4_size_analysis.csv`, `phase4_robustness_results.csv`, `phase4_video_benchmark.csv`, matplotlib PNG plots, error overlays, and robustness preview samples.
