# AquaGuard AI — System Architecture

## 1. High-Level Overview

AquaGuard AI is a modular computer vision system for detecting and analyzing floating plastic waste in aquatic imagery and video streams. The implemented codebase is organized as a unified Python monorepo combining a FastAPI backend, an interactive browser research dashboard, and an offline/runtime ML & classical CV pipeline.

```
┌───────────────────────────────────────────────────────────────────────────┐
│                 Browser Research Dashboard (HTML/CSS/JS)                  │
│  • Synchronized Model Selector (Baseline, Experiment B, Grouped YOLOv8n)   │
│  • Image Detection + Input Preview + Confidence / NMS IoU Sliders         │
│  • Module 2 Otsu Segmentation Masks & Geometric/Color Features            │
│  • Video Analysis + ByteTrack Unique Counting + Charts & CSV/JSON/HTML Export│
│  • Session Prediction History (localStorage) & Model Metrics Comparison   │
└────────────────────────────────────▲──────────────────────────────────────┘
                                     │ HTTP / Multipart Upload / JSON + Media
┌────────────────────────────────────▼──────────────────────────────────────┐
│                       FastAPI Backend (`app/main.py`)                     │
│  • GET  /                             • GET /api/v1/health                │
│  • GET  /api/v1/model-info            • GET /api/v1/samples               │
│  • GET  /api/v1/samples/{id}/preview  • POST /api/v1/predict/image        │
│  • POST /api/v1/predict/video         • GET  /api/v1/video/sessions/{id}/*│
│  • Static /media & /static            • Input validation & upload cleanup │
└───────────────────┬─────────────────────────────────┬─────────────────────┘
                    │                                 │
┌───────────────────▼───────────────┐   ┌─────────────▼─────────────────────┐
│   Module 1 & 2: Classical CV      │   │   Module 3: YOLOv8n Inference     │
│ • `ml_pipeline/preprocessing.py`  │   │ • `ml_pipeline/config.py`         │
│   Metadata extraction, LAB CLAHE, │   │   `.env`, `YOLO_CONFIG_DIR`,      │
│   aspect-preserving letterbox     │   │   `MODEL_REGISTRY` & validation   │
│ • `ml_pipeline/segmentation.py`   │   │ • `ml_pipeline/inference.py`      │
│   ROI Otsu + morphology masks     │   │   `PlasticDetector` (`plastic`)   │
│ • `ml_pipeline/features.py`       │   │   + `small`/`medium`/`large` area │
│   Area, solidity, compactness, RGB│   │ • `ml_pipeline/video_inference.py`│
└───────────────────────────────────┘   └───────────────────────────────────┘
```

---

## 2. Package & Data Flow Details

### 2.1 Configuration & Checkpoint Resolution (`ml_pipeline/config.py`)
- Loads workspace `.env` via `python-dotenv` (`override=False`) and guarantees a project-local `YOLO_CONFIG_DIR` (`./.ultralytics`) exists prior to importing/invoking Ultralytics YOLO.
- Defines `MODEL_REGISTRY`:
  - `baseline` (default): `artifacts/training/baseline-10ep/weights/best.pt`
  - `experiment_b` (optional): `artifacts/training/experiments/experiment-B-30ep/weights/best.pt`
  - `grouped_yolov8n` (optional): `artifacts/training/experiments/grouped-split-yolov8n/weights/best.pt`
- Validates checkpoint existence, non-empty size, optional PyTorch readability (`verify_load=True`), and threshold bounds (`(0.0, 1.0]`).

### 2.2 Image Inference Flow (`POST /api/v1/predict/image`)
1. FastAPI validates thresholds (`confidence`, `iou`), resolves the requested `model_key` / `model_path` (defaulting to `baseline`), and verifies image extension/integrity.
2. Uploaded files are written temporarily (`upload_<id>.<ext>`) inside `artifacts/predictions/web/` and unconditionally removed in a `finally:` block after processing.
3. `ml_pipeline/preprocessing.extract_image_metadata()` records image dimensions, channels, aspect ratio, format, and size.
4. `PlasticDetector.annotate()` runs YOLOv8n prediction, computes relative box area (`small` `< 1%`, `medium` `1–5%`, `large` `> 5%`), and renders annotated output (`annotated_<id>.jpg`) served via `/media/`.
5. When `enable_segmentation=true` and at least one detection is found, `ml_pipeline/segmentation.segment_detections()` extracts each bounding-box ROI, applies Otsu thresholding + morphological filtering, saves binary masks to `artifacts/predictions/web/segmentation/`, and extracts geometric/color descriptors (`ml_pipeline/features.py`).

### 2.3 Video Inference & Tracking Flow (`POST /api/v1/predict/video`)
1. FastAPI validates video format (`.mp4`, `.avi`, `.mov`, `.mkv`), thresholds, and selected checkpoint (`baseline`, `experiment_b`, or `grouped_yolov8n`).
2. `ml_pipeline/video_inference.process_video()` reads frames sequentially with OpenCV `cv2.VideoCapture`, runs `PlasticDetector` per frame, and (when `enable_tracking=True`) associates detections via `ml_pipeline/tracker.PlasticByteTracker` (configured from `ml_pipeline/trackers/bytetrack.yaml`).
3. Annotated frames (`ID #<n> | plastic <conf>`) are encoded as browser-compatible H.264 MP4 with `moov` `+faststart` metadata (`relocate_moov_faststart()`), returning both frame-level counts and per-track statistics (`track_statistics`, `total_unique_objects`, `size_distribution`, `frame_timeline`).
4. `ml_pipeline/analytics_export.py` stores sanitized video-session telemetry (`VideoSessionStore`) keyed by `session_id` (stripping filesystem paths) and powers session analytics charts plus CSV, JSON, and self-contained HTML report downloads (`GET /api/v1/video/sessions/{session_id}/...`).
5. Corrupted or unopenable uploaded videos raise `OSError`/`ValueError` and return HTTP `400`, with temporary `upload_*` inputs cleaned up in `finally:`.

### 2.4 Data Artifacts & Split Provenance
- `artifacts/yolo_dataset/`: Original TrashCan-derived YOLO split (`1,412` train / `341` val images, `374` val instances). Both `baseline` and `experiment_b` were trained on this split.
- `artifacts/yolo_dataset_video_grouped/`: Non-overlapping ROV video-ID-grouped split (`1,402` train / `351` val images, `0` shared video IDs) created via `ml_pipeline/prepare_grouped_split.py` for unbiased future retraining.
- `artifacts/evaluation/phase4/`: Comprehensive 3-model evaluation suite (`ml_pipeline/phase4_evaluate.py`, `ml_pipeline/robustness.py`), separated-split metrics, threshold sweeps, robustness tests, and error overlays displayed in Tab 5 (`GET /api/v1/analytics-summary`).
- `artifacts/training/onnx/best.onnx`: ONNX export of the baseline checkpoint benchmarked in Phase 2.
