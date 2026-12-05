# AquaGuard AI — Phase 4: Model Integration and Inference Reliability

**Date:** 2026-12-04  
**Scope:** Configuration-driven checkpoint selection, threshold calibration, cross-model image/video reliability benchmarking, FastAPI integration verification, and TrashCan sequence-leakage remediation.

---

## 1. Checkpoint Selection & Environment Configuration

Phase 4 adds a configuration-based checkpoint registry while keeping the verified **Original Baseline** (`artifacts/training/baseline-10ep/weights/best.pt`) as the production default and never overwriting or modifying any existing checkpoint.

- **Configuration & Registry (`ml_pipeline/config.py`)**:
  - `MODEL_REGISTRY` defines `"baseline"` (`artifacts/training/baseline-10ep/weights/best.pt`), `"experiment_b"` (`artifacts/training/experiments/experiment-B-30ep/weights/best.pt`), and `"grouped_yolov8n"` (`artifacts/training/experiments/grouped-split-yolov8n/weights/best.pt`, added in [Phase 1 Grouped Training](docs/phase1_grouped_training.md)), with alias normalization (`baseline-10ep`, `experiment-b`, `experiment-b-30ep`, `grouped-split-yolov8n`, `grouped`).
  - `resolve_model_checkpoint()` resolves relative paths against `BASE_DIR` (no hardcoded user-specific paths), validates file existence and non-empty byte size, and optionally checks PyTorch checkpoint loadability (`verify_load=True`).
  - `validate_threshold()` enforces `(0.0, 1.0]` bounds for confidence and NMS IoU thresholds.
  - `get_runtime_config()` reads `AQUAGUARD_MODEL` (default `"baseline"`), `AQUAGUARD_MODEL_PATH`, `DEFAULT_CONFIDENCE_THRESHOLD` (default `0.25`), `DEFAULT_IOU_THRESHOLD` (default `0.45`), and `DEVICE` (default `"cpu"`).
- **Environment Files (`.env`, `.env.example`)**:
  - Added `AQUAGUARD_MODEL=baseline` and `DEFAULT_IOU_THRESHOLD=0.45` alongside `DEFAULT_CONFIDENCE_THRESHOLD=0.25` and `YOLO_CONFIG_DIR=./.ultralytics`.
- **Inference Engine (`ml_pipeline/inference.py`)**:
  - `PlasticDetector` now accepts registry keys (`"baseline"`, `"experiment_b"`), `None` (active configured default), or file paths, rejects missing/empty checkpoints, and validates `confidence`/`iou` bounds.

---

## 2. Confidence Threshold Calibration (`nms_iou = 0.45`, `match_iou = 0.50`)

> **Calibration Notice:** All metrics below are measured on the existing TrashCan 341-image validation set (374 ground-truth boxes). Because 38 of 41 validation ROV video IDs overlap the training split, this sweep represents **validation operating-point calibration only**, not independent generalization proof.

Generated via `python -m ml_pipeline.phase4_benchmark` (results stored in `artifacts/evaluation/phase4_benchmark.json`):

### Original Baseline (`baseline-10ep/weights/best.pt`)

| Confidence | TP | FP | FN (Missed) | Precision | Recall | F1 | Missed (Small / Med / Large) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.25 | 279 | 89 | 95 | 0.7582 | 0.7460 | 0.7520 | 19 / 32 / 44 |
| 0.35 | 261 | 62 | 113 | 0.8080 | 0.6979 | 0.7489 | 25 / 38 / 50 |
| 0.40 | 257 | 51 | 117 | 0.8344 | 0.6872 | **0.7537** | 27 / 39 / 51 |
| 0.45 | 248 | 39 | 126 | 0.8641 | 0.6631 | 0.7504 | 29 / 42 / 55 |
| 0.49 | 240 | 38 | 134 | 0.8633 | 0.6417 | 0.7362 | 32 / 43 / 59 |

### Experiment B (`experiment-B-30ep/weights/best.pt`, stopped after Epoch 17/30)

| Confidence | TP | FP | FN (Missed) | Precision | Recall | F1 | Missed (Small / Med / Large) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.25 | 287 | 120 | 87 | 0.7052 | 0.7674 | 0.7350 | 11 / 29 / 47 |
| 0.35 | 273 | 83 | 101 | 0.7669 | 0.7299 | 0.7479 | 15 / 33 / 53 |
| 0.40 | 268 | 70 | 106 | 0.7929 | 0.7166 | 0.7528 | 16 / 34 / 56 |
| 0.45 | 265 | 61 | 109 | 0.8129 | 0.7086 | 0.7571 | 16 / 35 / 58 |
| 0.49 | 264 | 47 | 110 | 0.8489 | 0.7059 | **0.7708** | 17 / 35 / 58 |

**Calibration Summary:**
- At default `conf=0.25`, Experiment B achieves higher recall (`0.7674` vs `0.7460`, especially fewer missed small objects: `11` vs `19`) at the cost of higher false positives (`120` vs `89`).
- Raising Experiment B's confidence threshold to `0.45–0.49` cuts false positives from `120` down to `47–61` while still retaining higher recall (`0.7059–0.7086`) and higher F1 (`0.7571–0.7708`) than Baseline at any tested threshold on this validation set.
- Threshold filtering parity was verified (`threshold_filter_parity_verified = true` comparing filtered `conf >= 0.40` from `conf=0.25` vs direct `conf=0.40` inference).
- **Production Policy:** Original Baseline remains the default (`conf=0.25`, `iou=0.45`) until Experiment B or a retrained model is independently verified on the non-overlapping grouped split.

---

## 3. Direct Image Comparison (`conf=0.25`, `iou=0.45`, CPU)

Both checkpoints were run identically through `ml_pipeline.preprocessing.extract_image_metadata` and `PlasticDetector.annotate` across 5 identical scenes (`artifacts/evaluation/phase4_image_comparison/`):

| Image | Resolution | Baseline Detections | Baseline Top Conf / Size | Baseline Latency | Exp B Detections | Exp B Top Conf / Size | Exp B Latency | Schema Match |
|---|---|---:|---|---:|---:|---|---:|---|
| `new_test.jpg` | 1536×864 | 1 (`plastic`) | 0.8361 (`large`) | 92.25 ms | 1 (`plastic`) | 0.6573 (`large`) | 214.06 ms | Yes |
| `vid_000025_frame0000009.jpg` | 480×270 | 1 (`plastic`) | 0.5864 (`small`) | 77.48 ms | 1 (`plastic`) | 0.6719 (`small`) | 77.63 ms | Yes |
| `vid_000030_frame0000009.jpg` | 480×270 | 0 | — | 73.18 ms | 0 | — | 77.93 ms | Yes |
| `vid_000077_frame0000004.jpg` | 480×270 | 0 | — | 106.72 ms | 1 (`plastic`) | 0.6321 (`large`) | 101.23 ms | Yes |
| `vid_000109_frame0000013.jpg` | 480×360 | 1 (`plastic`) | 0.9198 (`large`) | 108.34 ms | 1 (`plastic`) | 0.8670 (`large`) | 107.41 ms | Yes |

Both models produced identical output schemas (`image_width`, `image_height`, `detection_count`, `detections`, `inference_time_ms`, and full `DetectionItem` fields including `class_id`, `class_name`, `confidence`, `bbox_area`, `relative_area`, and `size_category`).

---

## 4. Video Inference Comparison (`artifacts/sample_data/synthetic_test.mp4`, `conf=0.25`, `iou=0.45`, CPU)

| Metric | Original Baseline | Experiment B |
|---|---:|---:|
| Frames Processed | 30 / 30 | 30 / 30 |
| Total Detections | 30 | 30 |
| Avg Inference Latency | 97.84 ms | 95.35 ms |
| Avg Total Processing Latency | 100.75 ms | 98.16 ms |
| Total Processing Time | 3.02 s | 2.94 s |
| Processing FPS | 9.93 FPS | 10.19 FPS |
| Traced Python Peak (`tracemalloc`) | 3.21 MB | 3.45 MB |
| Output MP4 Readable (`cv2.VideoCapture`) | Yes (480×270 @ 10.0 FPS, 40,873 B) | Yes (480×270 @ 10.0 FPS, 41,428 B) |
| Output Artifact | `artifacts/predictions/phase4_baseline_video.mp4` | `artifacts/predictions/phase4_experiment_b_video.mp4` |

Error handling verified: invoking `process_video()` with a missing video file cleanly raises `FileNotFoundError`.

---

## 5. FastAPI Integration & Backward Compatibility (`app/main.py`)

Extended FastAPI endpoints via subclassed Pydantic models (`ActiveHealthResponse`, `ActiveModelInfoResponse`, `ActiveImagePredictionResponse`, `ActiveVideoPredictionResponse`) so all existing baseline keys and assertions remain unchanged while adding Phase 4 metadata:

- `GET /api/v1/health`: Exposes `active_model_key`, `default_confidence`, `default_iou` alongside `status`, `model_loaded`, `model_path`, `device`, `version`.
- `GET /api/v1/model-info`: Supports optional `?model_key=baseline|experiment_b`; returns active model metrics plus `available_models` catalog and defaults; returns HTTP `400` on nonexistent keys/paths.
- `POST /api/v1/predict/image` & `POST /api/v1/predict/video`: Support optional `model_key` / `model_path`, apply `.env` defaults (`DEFAULT_CONFIDENCE_THRESHOLD`, `DEFAULT_IOU_THRESHOLD`) when omitted, reject invalid thresholds (`<= 0.0` or `> 1.0`) or missing models with HTTP `400`, and record `model_key`, `model_path`, `confidence_threshold`, and `iou_threshold` in responses.

---

## 6. TrashCan Sequence Leakage Investigation & Grouped Split

### Root Cause
Inspecting `ml_pipeline/prepare_dataset.py` and `ml_pipeline/prepare_yolo.py` confirmed that both scripts ingest `instances_train_trashcan.json` and `instances_val_trashcan.json` directly from the upstream TrashCan release and preserve their split assignments verbatim. Because TrashCan split frames at the individual-frame level inside continuous ROV video recordings (`vid_XXXXXX`), **38 of 41** validation video IDs also appear in the training split (`94` train video IDs, `41` val video IDs; `0` exact duplicate MD5 image hashes).

### Non-Overlapping Video-ID-Grouped Split (`ml_pipeline/prepare_grouped_split.py`)
Created cleanly in `artifacts/yolo_dataset_video_grouped/` without modifying `artifacts/yolo_dataset/`:

| Property | Original `artifacts/yolo_dataset` | Grouped `artifacts/yolo_dataset_video_grouped` |
|---|---:|---:|
| Train Images / Boxes | 1,412 / 1,490 | 1,402 / 1,490 |
| Validation Images / Boxes | 341 / 374 | 351 / 374 |
| Train Unique Video IDs | 94 | 81 |
| Val Unique Video IDs | 41 | 16 |
| **Shared Video IDs (Leakage)** | **38** | **0** |
| Shared MD5 Hashes | 0 | 0 |
| YOLO Label & Pair Validation | Valid | Valid (`all_splits_valid = true`) |

Audit and split report stored in `artifacts/evaluation/phase4_grouped_split_report.json` and `artifacts/yolo_dataset_video_grouped/split_report.json`.

> **Training Provenance Note:** Both existing checkpoints (`baseline` and `experiment_b`) were trained on the original split (`artifacts/yolo_dataset/`), not on `artifacts/yolo_dataset_video_grouped/`. Therefore, no independent grouped-split generalization is claimed for either current checkpoint.

---

## 7. Verification Status

- **Automated Test Suite (`python -m pytest -v`):** **145 passed, 0 failed** (1 benign `StarletteDeprecationWarning` from `fastapi.testclient`) in `20.05s`, including 14 new Phase 4 tests in `tests/test_phase4.py`.
- **Live End-to-End FastAPI Check (`TestClient`):** Verified `GET /api/v1/health` (`active_model_key="baseline"`), `GET /api/v1/model-info` (both `baseline` and `model_key=experiment_b`), `POST /api/v1/predict/image` on `new_test.jpg` (Baseline conf `0.8361`, Exp B conf `0.6573`), and `POST /api/v1/predict/video` on `synthetic_test.mp4` (30 frames / 30 cumulative detections for both Baseline @ `15.78 FPS` and Exp B @ `16.18 FPS`).
- **Baseline Integrity:** Original baseline (`artifacts/training/baseline-10ep/weights/best.pt`) and source dataset (`artifacts/yolo_dataset/`) remain unmodified and the active production default.
