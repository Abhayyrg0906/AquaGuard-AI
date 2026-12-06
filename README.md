# AquaGuard AI

**AI-Based Floating Plastic Waste Detection, ROI Feature Extraction & Analytics Platform**

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)
![YOLOv8n](https://img.shields.io/badge/YOLOv8n-Ultralytics-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-4.11-5C3EE8?logo=opencv&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-203%20Passing-48B985)
![License](https://img.shields.io/badge/License-MIT-blue)

AquaGuard AI is an end-to-end computer vision system for detecting floating plastic debris in aquatic environments across images and video streams. It pairs **YOLOv8n** object detection with configurable checkpoint selection, optional post-detection classical ROI segmentation (Otsu + morphology), browser-compatible H.264 video rendering, and a dual-theme (**Dark / Light**) FastAPI research dashboard with Module 4 validation analytics.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dashboard Preview](#dashboard-preview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Computer Vision Techniques](#computer-vision-techniques)
- [Dataset](#dataset)
- [Model Training](#model-training)
- [Model Evaluation](#model-evaluation)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [API Endpoints](#api-endpoints)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Limitations and Future Work](#limitations-and-future-work)
- [Documentation and Acknowledgements](#documentation-and-acknowledgements)

---

## Project Overview

Floating plastic waste in rivers, canals, harbors, and coastal waters poses severe ecological hazards while remaining difficult to monitor manually at scale. AquaGuard AI provides a reproducible ML pipeline and web monitoring workbench to:

- Detect plastic waste objects (`class 0: plastic`) in still images and sequential video feeds on CPU.
- Dynamically switch between the **Original Baseline** checkpoint (production default), **Experiment B** (early-stopped candidate), and **Grouped-Split YOLOv8n** (trained on the zero-leakage video-grouped split) with configurable confidence and NMS IoU thresholds.
- Enrich bounding-box detections with optional post-detection Otsu ROI segmentation masks, shape geometry descriptors, and RGB/HSV color summaries.
- Inspect model evaluation comparisons, confidence threshold calibration curves, and PyTorch vs ONNX CPU runtime benchmarks directly in the browser.

---

## Dashboard Preview

The screenshot directory [`docs/assets/screenshots/`](docs/assets/screenshots/README.md) is prepared for visual captures of the live FastAPI dashboard. Automated Chrome DevTools capture was unavailable in this environment (`DevToolsActivePort` not active), so no synthetic mockups were generated.

| Screenshot Target | Description | Status |
|---|---|---|
| `docs/assets/screenshots/dashboard-overview.png` | Header, system health status, model selector, and workspace layout | Pending manual capture |
| `docs/assets/screenshots/image-detection.png` | Image inference output with bounding boxes, confidence scores, and size categories | Pending manual capture |
| `docs/assets/screenshots/video-analysis.png` | H.264 processed video playback with FPS, frame count, and latency telemetry | Pending manual capture |
| `docs/assets/screenshots/model-analytics.png` | Module 4 KPI cards, grouped comparison bars, calibration lines, and ONNX chart | Pending manual capture |
| `docs/assets/screenshots/dark-theme.png` | Default Dark palette (`#111820` canvas / `#43BFA5` accent) | Pending manual capture |
| `docs/assets/screenshots/light-theme.png` | Light palette (`#F2F5F3` canvas / `#168C79` accent) toggled in header | Pending manual capture |

> See [docs/assets/screenshots/README.md](docs/assets/screenshots/README.md) for capture guidelines before embedding PNGs here.

---

## Key Features

- **Underwater Plastic Waste Detection:** Single-class YOLOv8n detector tuned on aquatic debris imagery with relative-area geometric sizing (`small`, `medium`, `large`).
- **Image Inference:** Drag-and-drop image upload or sample selection with instant input preview, annotated bounding boxes, confidence scores, and structured object tables.
- **Video Analysis, ByteTrack Tracking & Exportable Reports:** Sequential OpenCV frame detection paired with two-stage **ByteTrack** (`ml_pipeline/tracker.py`) for unique debris counting, per-track telemetry charts, browser-compatible H.264 (`avc1`) `+faststart` MP4 streaming, and downloadable CSV, JSON, and HTML research reports (`ml_pipeline/analytics_export.py`).
- **Multi-Checkpoint Selection:** Synchronized model selector across Image, Video, and Analytics tabs (`baseline` default, optional `experiment_b`, and zero-leakage `grouped_yolov8n`).
- **CLAHE & Image Preprocessing:** Optional LAB-space CLAHE luminance enhancement, median denoising, sharpening, brightness/contrast tuning, and aspect-preserving letterboxing (`ml_pipeline/preprocessing.py`).
- **Otsu Segmentation & Contour Extraction:** Optional post-detection ROI binary mask generation using Gaussian smoothing, Otsu thresholding, elliptical morphological opening/closing, contour extraction, and geometric/color feature extraction (`ml_pipeline/segmentation.py`, `ml_pipeline/features.py`).
- **Performance & Robustness Analytics (Module 4 + Phase 4):** Theme-aware SVG charts for separated-split model comparisons, `0.10–0.80` confidence threshold sweeps, object size breakdowns, 8-transform underwater pixel robustness stress tests, and PyTorch vs ONNX CPU runtime benchmarks.
- **Dark & Light Themes:** Anti-flash CSS-variable theme system (`#111820` dark default and `#F2F5F3` light mode) persisted via `localStorage`.
- **Prediction History:** Browser `localStorage` session log (up to 50 runs) tracking timestamp, filename, model, thresholds, detections, and latency without retaining duplicate uploaded inputs on disk.
- **Hardened FastAPI Backend:** REST API with Pydantic schemas, extension/MIME/magic-byte upload validation, streaming size budgets (`HTTP 413`), canonical `sample_path` traversal protection (`HTTP 403`), bounded LRU model caching, readiness probe (`/api/v1/ready`), environment-scoped CORS, HTTP security headers, and automatic temporary upload cleanup.

---

## System Architecture

```mermaid
flowchart TB
    UI["Research Dashboard (HTML5 / CSS3 / Vanilla JS + SVG Charts)"]
    API["FastAPI Backend (app/main.py & app/schemas.py)"]
    CFG["Config & Checkpoint Registry (ml_pipeline/config.py)"]
    PREP["Module 1: Acquisition & Preprocessing (ml_pipeline/preprocessing.py)"]
    YOLO_IMG["Module 3: YOLOv8n Image Inference (ml_pipeline/inference.py)"]
    YOLO_VID["Module 3: YOLOv8n Video Inference + H.264 Faststart (ml_pipeline/video_inference.py)"]
    SEG["Module 2 Optional Post-Detection: Otsu ROI Segmentation & Features"]

    UI -->|"REST /api/v1/* & /media/*"| API
    API --> CFG
    API -->|"Image Metadata"| PREP
    API -->|"Image Detection"| YOLO_IMG
    API -->|"Video Stream"| YOLO_VID
    YOLO_IMG -->|"Optional when enable_segmentation=true"| SEG
```

> **Pipeline Separation:** Module 2 (Otsu ROI segmentation and feature extraction) runs strictly *after* YOLOv8n bounding-box detection on detected crops when enabled—it is not a mandatory pre-processing dependency before YOLO inference.

---

## Computer Vision Techniques

| Stage | Module | Techniques Implemented |
|---|---|---|
| **Preprocessing & Enhancement** | `ml_pipeline/preprocessing.py` | Header/format validation, RGB conversion, **LAB color space** split (`L` luminance channel), conservative **CLAHE**, **Median filtering** (`MedianFilter` denoising), **Image sharpening** (`ImageEnhance.Sharpness`), brightness/contrast adjustments, and **Letterbox resizing** (aspect-ratio preservation with padding) |
| **Object Detection & Tracking** | `ml_pipeline/inference.py`, `ml_pipeline/video_inference.py`, `ml_pipeline/tracker.py`, `ml_pipeline/onnx_inference.py` | **YOLOv8n** (`640×640` single-class `plastic` detection), **NMS** (`iou=0.45`), geometric sizing (`small` / `medium` / `large`), **ByteTrack** Kalman + two-stage Jonker-Volgenant tracking (`track_buffer=30`), and H.264 MP4 rendering with `moov` faststart |
| **Post-Detection ROI Segmentation** | `ml_pipeline/segmentation.py` | Grayscale conversion, **Gaussian smoothing** (`cv2.GaussianBlur`), **Otsu thresholding** (`THRESH_BINARY + THRESH_OTSU`), border-aware foreground polarity check, **Morphological opening and closing** (`MORPH_ELLIPSE`), and **Contour extraction** (`cv2.findContours` with `RETR_EXTERNAL`) |
| **Region Feature Extraction** | `ml_pipeline/features.py` | **Region feature extraction**: mask pixel area, contour area & perimeter, bounding aspect ratio, compactness, extent, solidity, and foreground mean **RGB / HSV** color descriptors |

---

## Dataset

The detection dataset is derived from TrashCan 1.0 annotations filtered to category `plastic` (`class 0`). An audit (`ml_pipeline/audit.py`, `ml_pipeline/prepare_grouped_split.py`) identified video-sequence overlap in the upstream TrashCan frame split and produced a separate non-overlapping split:

| Dataset Split | Train Images | Val Images | Total Images | Shared ROV Video IDs (`vid_XXXXXX`) | Notes |
|---|---:|---:|---:|---:|---|
| **Original Split** (`artifacts/yolo_dataset/`) | 1,412 (`1,490` boxes) | 341 (`374` boxes) | 1,753 | 38 of 41 val video IDs overlap train | Preserved untouched; **both existing checkpoints were trained on this split** |
| **Grouped Split** (`artifacts/yolo_dataset_video_grouped/`) | 1,402 (`1,490` boxes, 81 videos) | 351 (`374` boxes, 16 videos) | 1,753 | **0** | Zero-leakage video-grouped split used to train `grouped_yolov8n` |

> **Important Provenance Note:** `Original Baseline` and `Experiment B` checkpoints were trained on the **original split** (`artifacts/yolo_dataset/`), whereas `Grouped-Split YOLOv8n` (`grouped_yolov8n`) was trained cleanly on the **video-grouped split** (`artifacts/yolo_dataset_video_grouped/`, 0 shared video IDs).

---

## Model Training

Training runs used CPU transfer learning initialized from pretrained `yolov8n.pt` at `640×640` input resolution (`ml_pipeline/train.py`):

| Checkpoint | Registry Key | Status | Epochs Completed / Planned | Batch Size | Device | Dataset & Augmentation Notes |
|---|---|---|---:|---:|---|---|
| `artifacts/training/baseline-10ep/weights/best.pt` | `baseline` (Default) | Completed | **10 / 10** | 8 | CPU | Original split; Ultralytics default (`close_mosaic=10` disabled mosaic) |
| `artifacts/training/experiments/experiment-B-30ep/weights/best.pt` | `experiment_b` (Optional) | **Stopped Early** | **17 / 30** | 8 | CPU | Original split; mosaic active across all 17 epochs (`seed=42`) |
| `artifacts/training/experiments/grouped-split-yolov8n/weights/best.pt` | `grouped_yolov8n` (Optional) | Completed | **10 / 10** | 8 | CPU | **Video-grouped split** (0 shared video IDs, `mosaic=0.0`, `seed=42`, `1h 26m`) |

> **Note:** Original Baseline remains the active production default. Experiment B was gracefully stopped at Epoch 17/30 due to CPU duration, and `grouped_yolov8n` provides an unbiased zero-leakage benchmark trained exclusively on isolated video sequences.

---

## Model Evaluation

### Original Split Validation (`341` images, `374` instances)
Controlled rectangular validation (`imgsz=640`, `rect=True`, `iou=0.7`, `device=cpu`, `artifacts/evaluation/phase3_comparison/comparison_summary.json`):

| Metric | Baseline (`10 ep`) | Experiment B (`17/30 ep`) | Delta (Exp B − Baseline) |
|---|---:|---:|---:|
| **Precision** | 0.8344 | **0.8595** | +0.0251 |
| **Recall** | 0.6765 | **0.6979** | +0.0214 |
| **mAP@0.5** | 0.7959 | **0.8191** | +0.0232 |
| **mAP@0.5:0.95** | 0.5492 | **0.5543** | +0.0051 |

> **Original-Split Caveat:** Because 38 of 41 validation ROV video IDs overlap the training split in `artifacts/yolo_dataset/`, these scores do not reflect unseen-video generalization. At `conf=0.25`, Experiment B reduces missed small objects (`11` vs `19`) but increases false positives (`120` vs `89`); raising threshold to `0.45–0.49` lowers FPs to `47–61` (`artifacts/evaluation/phase4_benchmark.json`). *(The `/api/v1/model-info` baseline fields retain `0.7941` / `0.5490` for API backwards compatibility.)*

### Zero-Leakage Video-Grouped Validation (`351` images across `16` videos, `374` instances)
Independent evaluation (`artifacts/evaluation/grouped_split_comparison/grouped_comparison_summary.json`, `imgsz=640`, `rect=True`, `conf=0.25` error analysis):

| Model | Provenance / Independence | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Small Obj Recall |
|---|---|---:|---:|---:|---:|---:|
| **`grouped_yolov8n` (`10 ep`)** | **Independent** (**0** shared video IDs) | **0.5772** | **0.5642** | **0.4681** | **0.2768** | **0.7483** (`110/147`) |
| Original Baseline (`10 ep`) | *Non-independent (`350/351` images in orig train)* | *0.9182* | *0.8663* | *0.9103* | *0.6255* | *0.9252* |
| Experiment B (`17 ep`) | *Non-independent (`350/351` images in orig train)* | *0.8936* | *0.8312* | *0.9162* | *0.6055* | *0.9456* |

> Under strict zero-leakage evaluation on unseen ROV sequences, 10-epoch YOLOv8n achieves **mAP@0.5 = 0.4681** (`mAP@0.5:0.95 = 0.2768`) vs inflated original-split figures (`0.7959–0.8191`). Across both splits (`97` total TrashCan ROV videos), `96` were seen by either `original_train` or `grouped_train` (leaving only `vid_000130`, 1 image, globally unseen), so new external footage is required for a fair 3-model comparison. See [docs/phase1_grouped_training.md](docs/phase1_grouped_training.md) and [docs/phase4_model_evaluation.md](docs/phase4_model_evaluation.md) for full confidence sweeps, object-size recall, and 8-transform underwater robustness results.

---

## Installation

Setup instructions tested on Windows PowerShell with Python `3.14.7`:

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/Abhayyrg0906/AquaGuard-AI.git
   cd AquaGuard-AI
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   # Minimal production runtime dependencies (Python 3.14 / CPU)
   pip install -r requirements-prod.txt

   # Or full development & experiment snapshot
   # pip install -r requirements-current.txt
   ```

4. **Configure environment variables from `.env.example`:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Key defaults in `.env.example` (no private credentials required for local inference):
   ```ini
   API_ENV=development
   AQUAGUARD_DEBUG=false
   API_HOST=0.0.0.0
   API_PORT=8000
   API_CORS_ORIGINS=["http://127.0.0.1:8000","http://localhost:8000"]
   MAX_IMAGE_UPLOAD_MB=15
   MAX_VIDEO_UPLOAD_MB=100
   MAX_CONCURRENT_INFERENCE=4
   MAX_CONCURRENT_VIDEO_JOBS=2
   DEVICE=cpu
   AQUAGUARD_MODEL=baseline
   DEFAULT_CONFIDENCE_THRESHOLD=0.25
   DEFAULT_IOU_THRESHOLD=0.45
   YOLO_CONFIG_DIR=./.ultralytics
   ```

---

## Running the Application

Start the FastAPI web server from the repository root (`--workers 1` preserves the process-local `VideoSessionStore`):

```powershell
# Development server
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1

# Production mode (disables /docs, /redoc, /openapi.json when AQUAGUARD_DEBUG=false)
$env:API_ENV="production"; $env:AQUAGUARD_DEBUG="false"
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1 --timeout-graceful-shutdown 30
```

- **Dashboard UI:** `http://127.0.0.1:8000/`
- **Readiness Probe:** `http://127.0.0.1:8000/api/v1/ready`
- **Interactive OpenAPI Docs (non-production only):** `http://127.0.0.1:8000/docs`

> **Production & Docker Notes:** A `Dockerfile` (`python:3.14-slim`, non-root `appuser`) and `.dockerignore` are included; see [docs/phase5_production_deployment.md](docs/phase5_production_deployment.md) for reverse-proxy sizing, single-worker constraints, and container run instructions (`docker` was not installed on the local build host, so container build validation must run on the target Docker environment).

### Optional CLI Inference

```powershell
# Single-image inference
python -m ml_pipeline.inference --model baseline --source artifacts/sample_data/new_test.jpg --output artifacts/predictions/annotated_test.jpg

# Sequential video inference (H.264 + faststart MP4)
python -m ml_pipeline.video_inference --model artifacts/training/baseline-10ep/weights/best.pt --source artifacts/sample_data/synthetic_test.mp4 --output artifacts/predictions/baseline-video.mp4 --device cpu
```

---

## API Endpoints

| Method & Path | Purpose | Key Query / Form Parameters |
|---|---|---|
| `GET /api/v1/health` | Service status, checkpoint availability, device, and active threshold defaults | — |
| `GET /api/v1/ready` | Production readiness probe checking active `baseline` checkpoint & runtime limits (`200` / `503`) | — |
| `GET /api/v1/model-info` | Active checkpoint metrics (`YOLOv8n` baseline by default) and `available_models` catalog | `model_key` (`baseline` \| `experiment_b` \| `grouped_yolov8n`) |
| `GET /api/v1/analytics-summary` | Phase 2–4 evaluation, threshold calibration, ONNX benchmark, and split provenance JSON | — |
| `GET /api/v1/samples` | Lists curated sample image and video assets | — |
| `GET /api/v1/samples/{sample_id}/preview` | Serves curated sample image/video preview for the dashboard | `sample_id` path param |
| `POST /api/v1/predict/image` | Runs detection (+ optional Module 2 ROI segmentation) and cleans temporary uploads | `file` or `sample_id`/`sample_path`, `model_key`, `confidence` (`0.25`), `iou` (`0.45`), `enable_segmentation` (`true`) |
| `POST /api/v1/predict/video` | Runs frame-by-frame detection + ByteTrack tracking, stores session telemetry, writes H.264 MP4 to `/media/` | `file` or `sample_id`/`sample_path`, `model_key`, `confidence` (`0.25`), `iou` (`0.45`), `enable_tracking` (`true`) |
| `GET /api/v1/video/sessions/{session_id}/analytics` | Returns sanitized video-session analytics & histograms JSON | `session_id` path param |
| `GET /api/v1/video/sessions/{session_id}/export/csv` | Downloads per-track telemetry CSV (`aquaguard_tracks_<id>.csv`) | `session_id` path param |
| `GET /api/v1/video/sessions/{session_id}/export/json` | Downloads sanitized video-session summary & timeline JSON | `session_id` path param |
| `GET /api/v1/video/sessions/{session_id}/report` | Downloads self-contained printable HTML research report | `session_id` path param |

### Example Requests

```powershell
# Check API health and active model metadata
curl.exe -s http://127.0.0.1:8000/api/v1/health
curl.exe -s "http://127.0.0.1:8000/api/v1/model-info?model_key=experiment_b"

# Image inference with sample asset (or replace sample_id with -F "file=@path\to\image.jpg")
curl.exe -X POST http://127.0.0.1:8000/api/v1/predict/image ^
  -F "sample_id=sample_image_unseen" ^
  -F "model_key=baseline" ^
  -F "confidence=0.25" ^
  -F "iou=0.45" ^
  -F "enable_segmentation=true"

# Video inference returning /media/annotated_video_*.mp4
curl.exe -X POST http://127.0.0.1:8000/api/v1/predict/video ^
  -F "sample_id=sample_video_1" ^
  -F "model_key=baseline" ^
  -F "confidence=0.25" ^
  -F "iou=0.45"
```

---

## Project Structure

```text
AquaGuard-AI/
├── app/
│   ├── main.py                        # FastAPI server, media mount & inference routes
│   ├── schemas.py                     # Pydantic response & detection schemas
│   ├── static/
│   │   ├── css/style.css              # Dark/Light CSS-variable design system
│   │   └── js/
│   │       ├── app.js                 # Dashboard controller, uploads, history & video events
│   │       └── charts.js              # Theme-aware SVG analytics charts
│   └── templates/index.html           # 5-tab research workbench template
├── ml_pipeline/
│   ├── config.py                      # .env loader, YOLO_CONFIG_DIR & MODEL_REGISTRY
│   ├── security.py                    # Upload validation (MIME/magic bytes/size), traversal & path guards
│   ├── preprocessing.py               # Validation, metadata, LAB CLAHE, denoising, resize
│   ├── inference.py                   # PlasticDetector image inference wrapper
│   ├── video_inference.py             # Sequential video inference + H.264 faststart writer
│   ├── tracker.py                     # Session-isolated ByteTrack Kalman + Jonker-Volgenant tracker
│   ├── trackers/bytetrack.yaml        # Default ByteTrack configuration parameters
│   ├── analytics_export.py            # Sanitized session store, CSV/JSON/HTML exporters
│   ├── segmentation.py                # Post-detection Otsu & morphological ROI masks
│   ├── features.py                    # Geometric & RGB/HSV contour feature extraction
│   ├── train.py / evaluate.py         # YOLOv8n training & validation scripts
│   ├── augmentations.py               # Conservative underwater photometric preset
│   ├── export_onnx.py / onnx_inference.py / benchmark_onnx.py
│   ├── prepare_dataset.py / prepare_yolo.py / prepare_grouped_split.py
│   ├── audit.py / phase3_compare.py / phase4_benchmark.py
│   ├── robustness.py                  # Pixel-only underwater perturbation stress transforms
│   └── phase4_evaluate.py             # Comprehensive 3-model evaluation & CSV/JSON exports
├── tests/                             # Automated pytest unit & E2E API test suite
├── docs/                              # Technical documentation & assets/screenshots/
├── artifacts/                         # Checkpoints, ONNX model, datasets, evaluations & media
├── .env.example                       # Public environment & hardening configuration template
├── .dockerignore                      # Container build context exclusions
├── Dockerfile                         # Non-root python:3.14-slim CPU container definition
├── pyproject.toml                     # Pytest configuration
├── requirements-prod.txt              # Verified minimal runtime dependencies (Python 3.14)
└── requirements-current.txt           # Full environment package snapshot
```

---

## Testing

Run the complete test suite and frontend JavaScript syntax check:

```powershell
python -m pytest -v
node --check app/static/js/app.js
node --check app/static/js/charts.js
```

- **Latest Verified Automated Result:** **203 passed, 0 failed**, with one non-blocking `StarletteDeprecationWarning` from `fastapi.testclient` *(including 25 Phase 5 production-hardening & concurrency tests in `tests/test_phase5_hardening.py`)*.
- **Frontend JS Syntax:** Passed (`exit 0`) for both `app/static/js/app.js` and `app/static/js/charts.js`.
- **Live Server Verification:** End-to-end `uvicorn` checks verified `/api/v1/ready`, `/api/v1/health`, `/api/v1/model-info`, image inference, H.264 video inference with ByteTrack, `Range` media streaming (`206`), CSV/JSON/HTML exports, and `400`/`403`/`413` rejections.
- **Browser & Container Status:** Automated Chrome DevTools browser click-through was not re-run in Phase 5, and Docker container build was not run locally because `docker` is not installed on the build host.

---

## Limitations and Future Work

1. **Single-Class Plastic Detection:** Both models detect only class `0: plastic`; `small`/`medium`/`large` labels are geometric post-processing descriptors based on bounding-box relative area.
2. **Original vs Video-Grouped Generalization Gap:** `baseline` and `experiment_b` were trained on `artifacts/yolo_dataset/` (where 38 of 41 validation video IDs overlap train). A zero-leakage 10-epoch YOLOv8n (`grouped_yolov8n`) trained cleanly on `artifacts/yolo_dataset_video_grouped/` achieves unbiased `mAP@0.5 = 0.4681` and continues rising at Epoch 10, showing longer training (`25–30` epochs) or GPU fine-tuning can improve large-object unseen-video recall.
3. **Experiment B Early Stopping (`17/30` Epochs):** Experiment B was stopped early on CPU and exhibits more false positives at `conf=0.25` (`120` vs `89`), requiring higher operating confidence (`0.45–0.49`) or full completion.
4. **CPU Inference Throughput:** CPU video throughput (~5.5–21.4 FPS on `480×270` synthetic clips depending on model warmth) is below real-time HD edge requirements; GPU execution (`DEVICE=cuda`) and integrating `artifacts/training/onnx/best.onnx` into FastAPI are planned next steps.

---

## Documentation and Acknowledgements

### Project Documentation
- [System Architecture](docs/project_architecture.md)
- [Academic Modules Implementation](docs/module_implementation.md)
- [Dataset Specification](docs/dataset.md)
- [Model Architecture & Training Notes](docs/model.md)
- [Baseline Model Evaluation](docs/model_evaluation.md)
- [Phase 3 Model Improvement (Experiment B)](docs/model_improvement.md)
- [Phase 2 ONNX Optimization](docs/onnx_optimization.md)
- [Phase 4 Model Integration & Grouped Split](docs/phase4_model_integration.md)
- [Phase 1 (Retraining) Video-Grouped YOLOv8n Report](docs/phase1_grouped_training.md)
- [Phase 2 Video Object Tracking (ByteTrack)](docs/phase2_video_object_tracking.md)
- [Phase 3 Advanced Analytics & Exportable Reports](docs/phase3_advanced_analytics.md)
- [Phase 4 Comprehensive Model Evaluation & Robustness](docs/phase4_model_evaluation.md)
- [Phase 5 Dashboard & Deployment Guide](docs/phase5_dashboard_deployment.md)
- [Phase 5 Production Deployment & Hardening](docs/phase5_production_deployment.md)
- [Phase 6 Final Validation Report](docs/phase6_final_validation.md)
- [UI/UX Redesign & Module 4 Analytics](docs/ui_ux_redesign.md)
- [Video Analysis Playback Fix](docs/video_playback_fix.md)
- [Academic Demonstration Script](docs/demo_script.md)

### Acknowledgements
- **TrashCan 1.0 Dataset** for underwater marine debris imagery and bounding-box annotations.
- **Ultralytics YOLOv8** for the detection architecture, training, and validation framework.
- **FastAPI** and **OpenCV** for API serving, video encoding, and classical computer vision routines.
