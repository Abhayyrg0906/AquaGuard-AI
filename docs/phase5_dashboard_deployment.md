# AquaGuard AI — Phase 5: Dashboard Enhancement & Deployment Readiness

**Date:** 2026-12-05  
**Scope:** Research dashboard UI enhancements (synchronized model selector, client-side previews, inline error validation, prediction history), backend upload cleanup & sample preview endpoint, end-to-end verification, and deployment instructions.

---

## 1. Dashboard & Backend Enhancements

All existing design tokens, baseline defaults (`baseline`, `conf=0.25`, `iou=0.45`), and API response schemas are preserved while adding Phase 5 usability, reliability, and demonstration capabilities.

### 1.1 Model Selection & Checkpoint Info (`app/templates/index.html`, `app/static/js/app.js`)
- Added synchronized `<select>` controls (`#image-model-select` and `#video-model-select`) offering:
  - **Original Baseline (YOLOv8n, 10 Epochs — Default)** (`baseline` -> `artifacts/training/baseline-10ep/weights/best.pt`)
  - **Experiment B (YOLOv8n, 17/30 Epochs)** (`experiment_b` -> `artifacts/training/experiments/experiment-B-30ep/weights/best.pt`)
- Selecting a checkpoint updates both Image and Video panels, refreshes the header status badge (`#header-model-badge`), updates the compact Checkpoint Summary card (`#image-model-summary`, `#video-model-summary`), and queries `GET /api/v1/model-info?model_key=...` to update the **Module 4: Performance & Models** KPI cards and notes.
- Selecting Experiment B displays its epoch-17 validation profile and notes its `conf=0.45–0.49` false-positive calibration trade-off without changing the production default (`baseline`).

### 1.2 Image Detection & Segmentation Interface
- **Source Preview:** Displays an immediate client-side thumbnail preview (`#image-source-preview-box`) when uploading an image (`URL.createObjectURL`) or choosing a curated sample chip via `GET /api/v1/samples/{sample_id}/preview` in `app/main.py`.
- **Client & Server Validation:** Enforces `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tif`, `.tiff` formats, non-empty size, and `<= 20 MB` limits using accessible inline banners (`#image-input-error`, `role="alert"`) rather than blocking `alert()` popups.
- **Structured Outputs:** Displays items detected, inference latency, dimensions, format, active model & thresholds (`#stat-image-model`, `#stat-image-thresholds`), annotated bounding-box image, detections table (`plastic`, confidence, coordinates, area, relative area, `size_category`), and optional Otsu/morphological ROI segmentation in Tab 2.
- **No-Detection Guidance:** When `detection_count == 0`, displays a clear warning banner noting the active confidence threshold and checkpoint and advising threshold/sample adjustment.

### 1.3 Video Detection Interface & Error Handling
- Added synchronized model selector, `.mp4`/`.avi`/`.mov`/`.mkv` client validation (`<= 50 MB`), live CPU processing status (`#video-processing-status`, `aria-live="polite"`), selected model & thresholds strip (`#stat-video-model`, `#stat-video-thresholds`), cumulative detections, frame count, average latency, average FPS, and HTML5 `<video>` playback preview.
- Invalid or corrupted media uploads caught in `app/main.py` (`FileNotFoundError`, `ValueError`, `RuntimeError`, `OSError`) return clean HTTP `400` responses instead of HTTP `500`, and temporary `upload_*` copies in `artifacts/predictions/web/` are removed in `finally:` blocks after inference.

### 1.4 Prediction History (`#history-tab`)
- Added **Tab 4: Prediction History** (`data-tab="history-tab"`) with a live counter badge (`#history-count-badge`) and `Clear History` button.
- Stores up to 50 recent image/video runs in browser `localStorage` (`aquaguard_prediction_history_v1`), recording timestamp, type, uploaded/sample filename, selected model, confidence/IoU thresholds, detections count, and processing time without writing extra files on the server.

### 1.5 UI Quality & Accessibility
- Added ARIA `role="tablist"`, `role="tab"`, `aria-selected`, `aria-controls`, `role="tabpanel"`, `aria-live` status regions, `<label for="...">` associations, keyboard-accessible dropzones (`Enter`/`Space` activation), visible `:focus-visible` outlines, XSS-safe DOM escaping (`escapeHtml`), and responsive mobile/tablet breakpoints in `app/static/css/style.css`.

---

## 2. Deployment & Operations Guide

### 2.1 Prerequisites & Dependencies
- **Python:** Tested on Python `3.14.7` (CPU runtime; no GPU required).
- **Verified Active Core Packages:** `fastapi==0.165.0`, `uvicorn==0.54.0`, `ultralytics==8.4.215`, `torch==2.15.0+cpu`, `opencv-python==4.11.0`, `numpy==2.5.3`, `Pillow==12.3.0`, `python-dotenv`, `python-multipart`.
- Dependency snapshot is tracked in `requirements-current.txt`.

```powershell
# Windows PowerShell setup from repository root
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-current.txt
```

### 2.2 Configuration (`.env`)
Copy `.env.example` to `.env` and adjust public runtime settings as needed (do not commit private secrets):

```ini
API_ENV=development
API_HOST=0.0.0.0
API_PORT=8000

DEVICE=cpu
AQUAGUARD_MODEL=baseline
DEFAULT_CONFIDENCE_THRESHOLD=0.25
DEFAULT_IOU_THRESHOLD=0.45
YOLO_CONFIG_DIR=./.ultralytics
```

- `YOLO_CONFIG_DIR=./.ultralytics` ensures Ultralytics stores configuration inside the project workspace rather than user-global `AppData` directories.
- Optional override: set `AQUAGUARD_MODEL=experiment_b` or `AQUAGUARD_MODEL_PATH=<relative-path>` if switching the default startup checkpoint via environment.

### 2.3 Starting the FastAPI Application

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000/` in a web browser.

### 2.4 Using the Dashboard
1. **Health Check:** Confirm the top-right status indicator reads `Model Online (CPU)` (`GET /api/v1/health`) and `Original Baseline • CPU`.
2. **Model Selection:** Choose `Original Baseline` (default) or `Experiment B` in the **Model Checkpoint** dropdown on either Image or Video tabs.
3. **Image Inference:** Drag/drop or select a sample image, verify the input preview, adjust **Confidence** (`0.25` default; `0.45–0.49` recommended when testing Experiment B precision) and **NMS IoU** (`0.45` default), and click **Run Plastic Detection**. Inspect Tab 2 for Otsu ROI masks and shape/color features.
4. **Video Inference:** Switch to **Video Analysis**, upload a clip or pick `Synthetic Water Video`, choose a model/threshold, and click **Process Video Feed**.
5. **Prediction History & Metrics:** Inspect recorded runs under **Prediction History** and compare checkpoint validation metrics under **Module 4: Performance & Models**.

---

## 3. Verification & Test Results

### 3.1 Automated Test Suite (`python -m pytest -v`)
- **Result:** **151 passed, 0 failed** (1 benign `StarletteDeprecationWarning` from `fastapi.testclient`) in `28.82s`.
- **New Phase 5 Tests (`tests/test_phase5.py`):**
  - `test_dashboard_phase5_elements_and_static_assets`
  - `test_sample_preview_endpoint`
  - `test_e2e_baseline_and_experiment_b_image_prediction`
  - `test_e2e_baseline_and_experiment_b_video_prediction`
  - `test_e2e_no_detection_handling_image_and_video`
  - `test_e2e_invalid_file_handling_and_temp_cleanup`

### 3.2 Live Server & Syntax Verification
- **Frontend JavaScript Syntax (`node --check app/static/js/app.js`):** Passed (exit code `0`).
- **Live HTTP E2E Probe against running Uvicorn (`http://127.0.0.1:8011`):**
  - `GET /` → `200`, `GET /api/v1/health` → `healthy`, `GET /api/v1/samples/sample_image_unseen/preview` → `200`
  - `GET /api/v1/model-info` → `baseline`; `?model_key=experiment_b` → `experiment_b`
  - `POST /api/v1/predict/image` (`baseline`, `conf=0.25`) → `1` detection (`3788.74 ms` cold first inference)
  - `POST /api/v1/predict/image` (`experiment_b`, `conf=0.45`) → `1` detection (`142.81 ms`)
  - `POST /api/v1/predict/image` (`baseline`, `conf=0.99`) → `0` detections (no-detection handling verified)
  - `POST /api/v1/predict/video` (`baseline`, `conf=0.25`) → `30` frames, `30` detections, `16.18 FPS`
  - `POST /api/v1/predict/video` (`experiment_b`, `conf=0.45`) → `30` frames, `30` detections, `16.81 FPS`
  - `POST /api/v1/predict/image` with invalid `.txt` upload → HTTP `400`
  - `GET /media/...` for annotated image and MP4 outputs → `200`

---

## 4. Known Limitations

- **Live Browser DevTools Automation:** Automated Chrome DevTools browser driving (`chrome_devtools` MCP) could not connect on this host because Chrome remote debugging (`DevToolsActivePort`) was not active. Client-side JS syntax (`node --check`), served HTML/JS/CSS routes, and live FastAPI HTTP E2E workflows were verified instead; visual screenshot capture in Chrome remains optional on a desktop session with remote debugging enabled.
- **Temporary Annotated Media Output:** While temporary uploaded *inputs* (`upload_*`) are deleted immediately in `finally:` blocks, rendered *output* files served under `/media/` (`annotated_*.jpg`, `annotated_video_*.mp4`) remain in `artifacts/predictions/web/` for playback/display and may need periodic cleanup in long-running deployments.
- **CPU Video Latency:** Sequential CPU inference makes long or high-resolution videos slow; short clips (`<= 30–60s` or `480×270`) are recommended unless GPU inference (`DEVICE=cuda`) is configured.
- **Upstream Dataset Leakage (Pre-Retraining):** Experiment B validation metrics on the original TrashCan split (`38/41` val video overlap) are for calibration only; independent evaluation requires training/evaluating on `artifacts/yolo_dataset_video_grouped/`.
