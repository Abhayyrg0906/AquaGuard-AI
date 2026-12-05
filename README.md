# AquaGuard AI

AI-Based Plastic Waste Detection in Water Bodies Using Computer Vision

---

## Project Overview

AquaGuard AI is a software system designed to automate the detection, localization, and classification of floating plastic waste in water bodies (rivers, oceans, lakes, and canals). By utilizing computer vision and machine learning models, the system processes image and video inputs to identify floating debris, helping environmental organizations, local authorities, and automated cleanup systems target pollution hotspots.

---

## Implemented Architecture

AquaGuard AI is implemented as a unified Python monorepo powered by a **FastAPI** backend, an interactive **HTML5 / CSS3 / Vanilla JavaScript** research dashboard, and a modular **YOLOv8n + Classical CV (Otsu/Morphology)** ML pipeline:

```
                  ┌────────────────────────────────────────┐
                  │   HTML5 / CSS3 / JS Research Dashboard │
                  │  (Model Select, Image/Video, History)  │
                  └───────────────────▲────────────────────┘
                                      │  REST API (/api/v1/*)
                                      │  Media Static (/media/*)
                  ┌───────────────────▼────────────────────┐
                  │         FastAPI Backend (app/)         │
                  │    Validation, Thresholds, Inference   │
                  └───────────────────▲────────────────────┘
                                      │
                  ┌───────────────────▼────────────────────┐
                  │       ML & CV Pipeline (ml_pipeline/)  │
                  │ YOLOv8n • Preprocessing • Otsu/Features│
                  │ Config Registry • Audit • Grouped Split│
                  └────────────────────────────────────────┘
```

### Core Components

1. **ML & Computer Vision Pipeline (`ml_pipeline/`)**
   - `config.py`: Project-local Ultralytics settings (`YOLO_CONFIG_DIR=./.ultralytics`), `.env` loading, `MODEL_REGISTRY` (`baseline` default and optional `experiment_b`), checkpoint validation, and threshold bounds checks.
   - `preprocessing.py`: Image validation, metadata extraction, LAB-space CLAHE luminance enhancement, and aspect-ratio preserving resize.
   - `segmentation.py` & `features.py`: Post-detection Otsu thresholding + morphological ROI segmentation and geometric/color feature extraction.
   - `inference.py` & `video_inference.py`: Single-class YOLOv8n detector (`plastic`) with `small` / `medium` / `large` area categorization and sequential video processing.
   - `prepare_dataset.py`, `prepare_yolo.py`, `prepare_grouped_split.py`, `audit.py`: Dataset conversion, dataset auditing, and zero-leakage video-ID-grouped split builder (`artifacts/yolo_dataset_video_grouped/`).

2. **FastAPI Backend & Dashboard (`app/`)**
   - `app/main.py` & `app/schemas.py`: REST API (`/api/v1/health`, `/api/v1/model-info`, `/api/v1/samples`, `/api/v1/samples/{id}/preview`, `/api/v1/predict/image`, `/api/v1/predict/video`), Pydantic response models, corrupted-upload `400` validation, and `finally:` temporary upload cleanup.
   - `app/templates/index.html`, `app/static/css/style.css`, `app/static/js/app.js`: Multi-tab academic demonstration UI supporting checkpoint switching, local image preview, confidence/NMS IoU sliders, segmentation inspection, video playback, and browser-stored prediction history (`localStorage`).

---

## Repository Structure

```text
AquaGuard-AI/
├── app/                          # FastAPI application, schemas, templates & static JS/CSS
├── ml_pipeline/                  # Training, evaluation, preprocessing, segmentation, inference & audits
├── tests/                        # Automated pytest suite
├── docs/                         # Technical reports, architecture, demo script & deployment docs
├── artifacts/                    # Datasets, trained weights, ONNX export, evaluations & predictions
├── .env.example                  # Public environment variable template
├── pyproject.toml                # Pytest configuration
├── requirements-current.txt      # Verified Python environment snapshot
└── README.md                     # Project overview and usage guide
```

---

## Academic Modules Overview

The AquaGuard AI architecture is organized into four academic and engineering modules (detailed specifications in [docs/module_implementation.md](file:///c:/Projects/AquaGuard-AI/docs/module_implementation.md)):

1. **Module 1: Water Body Image Acquisition and Preprocessing** (`ml_pipeline/preprocessing.py`)
   - Image integrity validation, corrupt file handling, and structural metadata extraction.
   - Conservative aquatic enhancement (luminance CLAHE in LAB space, aspect-ratio preserving letterboxing, median denoising).
2. **Module 2: Plastic Waste Segmentation and Feature Extraction** (`ml_pipeline/segmentation.py`, `ml_pipeline/features.py`)
   - Post-detection region of interest (ROI) extraction and classical foreground segmentation (Otsu thresholding + morphological opening/closing).
   - Geometric (area, perimeter, compactness, aspect ratio, extent, solidity) and color (mean RGB/HSV) feature vectors.
   - Persistent mask storage in `artifacts/segmentation/`.
3. **Module 3: Plastic Waste Detection and Classification** (`ml_pipeline/inference.py`, `ml_pipeline/train.py`)
   - Single-class YOLOv8n object detection (`plastic`).
   - Geometric size categorization (`small` <1%, `medium` 1-5%, `large` >5% of image area).
4. **Module 4: Environmental Monitoring Dashboard and Performance Evaluation** (`app/main.py`, `ml_pipeline/performance.py`)
   - FastAPI backend and interactive web dashboard featuring live detection, segmentation mask preview, feature inspections, and video telemetry.
   - Runtime performance evaluation tracker.

---

## ML Pipeline Workflow

The ML Pipeline in this repository operates in a sequential flow from dataset preparation to inference:

```
    Dataset Preparation
            ↓
      Model Training
            ↓
     Model Evaluation
            ↓
  Batch Image Inference
            ↓
  Video Stream Inference
```

### 1. Dataset Preparation
Ensure the raw COCO format dataset is downloaded and prepared. Run the preparation script:
```bash
python -m ml_pipeline.prepare_dataset
```

### 2. Model Training
To train the baseline model (10 epochs on CPU):
```bash
python -m ml_pipeline.train \
    --data "artifacts/yolo_dataset/dataset.yaml" \
    --model "yolov8n.pt" \
    --epochs 10 \
    --imgsz 640 \
    --batch 8 \
    --device cpu \
    --project "artifacts/training" \
    --name "baseline-10ep"
```

### 3. Model Evaluation
To evaluate the trained model on the validation split:
```bash
python -m ml_pipeline.evaluate \
    --model "artifacts/training/baseline-10ep/weights/best.pt" \
    --data "artifacts/yolo_dataset/dataset.yaml" \
    --device cpu \
    --output "artifacts/evaluation/baseline-10ep"
```

### 4. Image Inference
To perform inference on a single image and save the annotated output:
```bash
python -m ml_pipeline.inference \
    --model "artifacts/training/baseline-10ep/weights/best.pt" \
    --source "path/to/image.jpg" \
    --output "artifacts/predictions/annotated_single.jpg"
```
To run batch inference on 20 validation images:
```bash
python -m ml_pipeline.inference \
    --model "artifacts/training/baseline-10ep/weights/best.pt" \
    --source "artifacts/yolo_dataset/images/val" \
    --output "artifacts/predictions" \
    --max-images 20
```

### 5. Video Inference
To run sequential inference on an input video:
```bash
python -m ml_pipeline.video_inference \
    --model "artifacts/training/baseline-10ep/weights/best.pt" \
    --source "artifacts/sample_data/synthetic_test.mp4" \
    --output "artifacts/predictions/baseline-10ep-video.mp4" \
    --device cpu
```

---

## Web Application Demo Interface

AquaGuard AI includes an integrated web application powered by **FastAPI** that serves both a REST API and a responsive demo dashboard.

### 1. Starting the Application

Configure `.env` from `.env.example` (uses project-local `YOLO_CONFIG_DIR=./.ultralytics` and keeps `AQUAGUARD_MODEL=baseline` by default), install dependencies from `requirements-current.txt`, and launch the server:
```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open your browser and navigate to: `http://127.0.0.1:8000/`

### 2. Web Interface Features

- **Model Checkpoint Selector:** Switch dynamically between **Original Baseline** (`baseline`, default) and **Experiment B** (`experiment_b`, stopped at Epoch 17) across Image and Video workflows.
- **Image Detection Tab (Module 1 & 3):**
  - Drag-and-drop custom aquatic images or select curated validation/test samples with instant source preview.
  - Dynamically adjust Confidence (`0.25` default) and NMS IoU (`0.45` default) thresholds.
  - View annotated bounding boxes, confidence scores, object size categories, and inline empty/error guidance.
- **Segmentation & Features Tab (Module 2):** Inspect Otsu binary ROI masks, contour metrics, and RGB color descriptors.
- **Video Analysis Tab:**
  - Upload video clips or run the synthetic water body test video with live CPU status feedback, processed video playback, frame count, detections, and FPS.
- **Prediction History Tab:** Session history persisted in browser `localStorage` without keeping duplicate uploaded files on disk.
- **Model Performance & Baseline Tab (Module 4):**
  - Compare verified checkpoint metrics (Baseline: Precision `83.44%`, Recall `67.65%`, mAP@0.5 `79.41%`, mAP@0.5:0.95 `54.90%`) and Experiment B's validation profile.

### 3. Core REST API Endpoints

- `GET /` - Interactive Demo Web Interface.
- `GET /api/v1/health` - System health, active model key, device, and default threshold settings.
- `GET /api/v1/model-info` - Active or requested (`?model_key=...`) checkpoint metadata, catalog, and metrics.
- `GET /api/v1/samples` & `GET /api/v1/samples/{sample_id}/preview` - Curated sample list and image/video preview.
- `POST /api/v1/predict/image` - Executes plastic detection + optional Otsu ROI segmentation with temporary upload cleanup.
- `POST /api/v1/predict/video` - Executes sequential frame detection with temporary upload cleanup.
- Interactive Swagger API documentation: `http://127.0.0.1:8000/docs`

---

## Documentation Index

- [docs/project_architecture.md](file:///c:/Projects/AquaGuard-AI/docs/project_architecture.md) — End-to-end implemented system architecture and data flows
- [docs/module_implementation.md](file:///c:/Projects/AquaGuard-AI/docs/module_implementation.md) — Four academic modules specification
- [docs/model_improvement.md](file:///c:/Projects/AquaGuard-AI/docs/model_improvement.md) — Phase 3 dataset audit, Experiment B (17 epochs) & error analysis
- [docs/phase4_model_integration.md](file:///c:/Projects/AquaGuard-AI/docs/phase4_model_integration.md) — Checkpoint registry, threshold calibration & zero-leakage grouped split
- [docs/phase5_dashboard_deployment.md](file:///c:/Projects/AquaGuard-AI/docs/phase5_dashboard_deployment.md) — Dashboard enhancements & deployment readiness guide
- [docs/phase6_final_validation.md](file:///c:/Projects/AquaGuard-AI/docs/phase6_final_validation.md) — Final validation checklist, integrity verification & limitations
- [docs/demo_script.md](file:///c:/Projects/AquaGuard-AI/docs/demo_script.md) — Step-by-step academic demonstration script

---

## Current Trained Baseline

- **Model Checkpoint:** `artifacts/training/baseline-10ep/weights/best.pt`
- **Validation Dataset:** 341 images, 374 instances
- **Baseline Metrics:**
  - **Precision:** 0.8344
  - **Recall:** 0.6765
  - **mAP@0.5:** 0.7941
  - **mAP@0.5:0.95:** 0.5490

---

## Current Inference & Video Artifacts

- **Batch Predictions:** Annotated validation images `test-1.jpg` to `test-20.jpg` are generated under `artifacts/predictions/` alongside a detection report at `artifacts/predictions/predictions.json`.
- **Processed Video:** The processed validation video is output to `artifacts/predictions/baseline-10ep-video.mp4` showing frame-by-frame annotations.

---

## Current Limitations & Next Improvements

### Current Limitations:
1. **Single-Class Baseline:** Both checkpoints detect class `0: plastic` only (size categories are post-processing geometric descriptors, not separate trained classes).
2. **TrashCan Video-Sequence Overlap in Original Training Split:** Both Original Baseline and Experiment B checkpoints were trained on `artifacts/yolo_dataset` (`38` of `41` val ROV video IDs overlap train). A clean, non-overlapping video-grouped dataset (`artifacts/yolo_dataset_video_grouped/`, `0` shared video IDs) has been prepared for future training, so current metrics do not represent independent grouped-split generalization.
3. **Experiment B Early Stopping & Low-Threshold FPs:** Experiment B stopped after 17/30 epochs on CPU; it improves small-object recall and mAP@0.5 but produces more false positives at `conf=0.25` (`120` vs `89`), making threshold calibration (`conf=0.45–0.49`) helpful when inspecting Experiment B.
4. **CPU Throughput Constraint:** Sequential CPU video processing achieves ~9.9–16.8 FPS on `480×270` synthetic clips depending on active checkpoint/warmth, which limits real-time HD streaming without GPU execution.

### Next Improvements:
1. **Retrain on Non-Overlapping Grouped Split:** Train and benchmark models on `artifacts/yolo_dataset_video_grouped/dataset.yaml` (GPU recommended) for uncorrupted sequence-level generalization metrics.
2. **Threshold & ONNX Runtime Deployment Integration:** Integrate `artifacts/training/onnx/best.onnx` directly into FastAPI inference and tune operating thresholds for deployment.
3. **Multi-Class Debris Taxonomy:** Expand training labels beyond `plastic` to additional marine pollutants.

