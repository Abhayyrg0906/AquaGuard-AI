# AquaGuard AI: Complete Technical Analysis and Implementation Report

**Document Version:** 1.0.0  
**Project Name:** AquaGuard AI  
**Project Subtitle:** AI-Based Plastic Waste Detection in Water Bodies Using Computer Vision  
**Inspection Date:** November 23, 2026  
**Repository Working Directory:** `C:\Projects\AquaGuard-AI`  
**Evaluation Target Checkpoint:** `artifacts/training/baseline-10ep/weights/best.pt`  

---

## 1. Project Overview

### 1.1 Project Title and Problem Statement
- **Project Title:** AquaGuard AI — AI-Based Plastic Waste Detection in Water Bodies Using Computer Vision.
- **Problem Statement:** Macro-plastic litter in marine and freshwater aquatic systems (rivers, lakes, canals, coastal zones, and oceans) is a devastating environmental hazard. Macro-plastics degrade into toxic microplastics, entangle aquatic fauna, and obstruct stormwater/drainage infrastructure. Existing aquatic debris monitoring relies predominantly on manual visual observation, localized physical sampling, or post-cleanup tallying—methods that are labor-intensive, hazardous, geographically constrained, and incapable of providing real-time operational alerts.

### 1.2 Main Objective and Purpose
AquaGuard AI was conceived to automate the localization, quantification, and spatial/morphological analysis of floating plastic waste in aquatic imagery and video streams. The platform bridges deep-learning object detection with classical digital image processing and an interactive web monitoring dashboard to create an end-to-end, production-grade computer vision pipeline.

### 1.3 Proposed Solution Architecture
The project is architected around four distinct academic and operational modules:
1. **Module 1 (Water Body Image Acquisition and Preprocessing):** Handles media ingestion, file integrity verification, structural metadata extraction, and conservative aquatic contrast enhancement (CLAHE on luminance channel, letterbox resizing, edge-preserving denoising).
2. **Module 2 (Plastic Waste Segmentation and Feature Extraction):** A post-detection Region-of-Interest (ROI) classical segmentation engine using Otsu adaptive thresholding and morphological filtering, followed by extraction of geometric metrics (contour area, perimeter, compactness, solidity, extent) and color distributions (mean RGB/HSV).
3. **Module 3 (Plastic Waste Detection and Classification):** An anchor-free deep-learning object detector (Ultralytics YOLOv8n) trained specifically on aquatic plastic waste, outputting localized bounding boxes, confidence scores, and geometric size categories (`small`, `medium`, `large`).
4. **Module 4 (Environmental Monitoring Dashboard and Performance Evaluation):** An asynchronous FastAPI backend exposing REST API endpoints paired with an interactive browser dashboard for real-time image analysis, video stream playback, mask inspection, and performance telemetry.

### 1.4 Application Domain and Use Cases
- **Municipal Waterway & Canal Authorities:** Automated monitoring of urban stormwater canals and debris collection booms.
- **Environmental NGOs & Marine Conservationists:** Surveying plastic litter density along riverbanks, lakeshores, and coastal waters using drone or fixed-camera feeds.
- **Autonomous Surface Vessels (ASVs):** Computer vision guidance for unmanned aquatic trash-skimming boats.
- **Port & Harbor Operators:** Continuous water surface debris monitoring to prevent navigational hazards.

---

## 2. Technology Stack

### 2.1 Programming Languages
- **Python (v3.11.15 / v3.14.7):** Primary backend, ML pipeline, training, evaluation, preprocessing, and segmentation.
- **JavaScript (ES6+):** Frontend application logic, DOM manipulation, asynchronous Fetch API handling.
- **HTML5 & CSS3:** Semantic markup and custom responsive styling for the monitoring dashboard.

### 2.2 Frameworks and Core Libraries
| Category | Framework / Library | Version (Active Environment) | Purpose in Codebase |
|---|---|---|---|
| **Deep Learning** | `ultralytics` | 8.4.215 (baseline evaluated: 8.4.128) | YOLOv8 model loading, training (`model.train`), validation (`model.val`), and inference (`model.predict`) |
| **Deep Learning Engine** | `torch` | 2.15.0+cpu (baseline: 2.13.0+cpu) | PyTorch tensor operations, CPU inference engine |
| **Deep Learning Vision** | `torchvision` | 0.29.2 (baseline: 0.18.0) | Computer vision utilities for PyTorch |
| **Web Backend** | `fastapi` | 0.165.0 | High-performance asynchronous REST API framework (`app/main.py`) |
| **ASGI Server** | `uvicorn` | 0.54.0 | Asynchronous Server Gateway Interface for running FastAPI |
| **Data Validation** | `pydantic` | 2.14.4 (core: 2.50.5) | Request/response schema definitions and type validation (`app/schemas.py`) |
| **Image Processing** | `opencv-python` (`cv2`) | 4.11.0.86 | ROI cropping, CLAHE color conversion, Otsu thresholding, contour extraction, video read/write |
| **Image Manipulation** | `Pillow` (`PIL`) | 12.3.0 | Format validation, EXIF/metadata extraction, aspect-ratio letterboxing, sharpening |
| **Scientific Computing** | `numpy` | 2.5.3 | Array manipulations, coordinate normalization, mask calculations |
| **Form Handling** | `python-multipart` | 0.0.34 | Uploading image/video files via multipart/form-data |
| **Testing** | `pytest` | 9.2.0 | Automated unit and integration testing suite (109 tests) |
| **Configuration** | `python-dotenv` | 1.2.4 | Environment variable loading (`.env`) |
| **Serialization** | `pyyaml` | 6.0.4 | Dataset configuration YAML generation and parsing |

### 2.3 Development Tools and Platforms
- **Operating System:** Microsoft Windows (Windows 10 / 11 AMD64).
- **Shell / Terminal:** Windows PowerShell.
- **Package & Environment Management:** `pip`, `uv` cache.
- **Version Control:** Git.

### 2.4 Database Connectivity Status
- **Current Runtime State:** **No active database connection.**
- **Architectural Specification:** PostgreSQL is documented in `ARCHITECTURE.md` and `PROJECT_SPEC.md` as the target persistent store for historical detections, environmental metrics, and geospatial coordinates. However, in the current implementation, all predictions, binary masks, and annotated media are stored as local filesystem artifacts under `artifacts/predictions/` and `artifacts/segmentation/`.

### 2.5 Hardware Requirements
- **Inference (CPU):** Minimum 2-core x86_64 CPU, 4 GB RAM. Verified baseline inference latency is ~127 ms per frame (~7.51 FPS on video).
- **Training (CPU):** Multi-core CPU with at least 8 GB RAM. (A 10-epoch training run on CPU takes ~1 hour 27 minutes).
- **Training (GPU - Recommended for Scale):** NVIDIA GPU with CUDA 11.8/12.X and $\ge 6\text{ GB}$ VRAM for training larger YOLO models (YOLOv8s/m) beyond 10 epochs.

---

## 3. Project Folder Structure

### 3.1 Directory Tree
```text
C:\Projects\AquaGuard-AI
│
├── .env.example                               # Environment variable templates
├── .gitignore                                 # Git exclusion rules (datasets, weights, cache)
├── ARCHITECTURE.md                            # High-level system architecture documentation
├── CONTRIBUTING.md                            # Contribution and code-style guidelines
├── DECISIONS.md                               # Architecture Decision Records (ADRs)
├── LICENSE                                    # MIT License file
├── PROJECT_SPEC.md                            # Comprehensive engineering specification
├── pyproject.toml                             # Pytest and project build configuration
├── README.md                                  # Repository overview and quickstart instructions
├── requirements-current.txt                   # Complete frozen environment dependencies
├── ROADMAP.md                                 # Multi-milestone execution plan
├── structure.txt                              # Repository layout snapshot
├── yolov8n.pt                                 # Pretrained YOLOv8-nano baseline weights (6.55 MB)
│
├── app/                                       # FastAPI Web Application & Interface
│   ├── __init__.py
│   ├── main.py                                # Backend entrypoint, API routes, media mounts
│   ├── schemas.py                             # Pydantic v2 request and response models
│   ├── static/                                # Frontend static assets
│   │   ├── css/
│   │   │   └── style.css                      # Custom dashboard responsive stylesheet
│   │   └── js/
│   │       └── app.js                         # Dynamic frontend interaction and API client
│   └── templates/
│       └── index.html                         # Multi-tab single-page web dashboard
│
├── artifacts/                                 # Generated Assets, Datasets, Checkpoints, Media
│   ├── dataset_report.json                    # Full static audit of raw TrashCan dataset
│   ├── dataset_report.md                      # Human-readable raw dataset audit report
│   ├── preparation_report.json                # Summary of COCO-to-YOLO conversion
│   ├── preparation_report.md                  # Markdown conversion summary & box repair metrics
│   ├── training_report.json                   # Metadata from initial smoke test
│   ├── training_report.md                     # Initial training report
│   │
│   ├── dataset/                               # Alternate output directory for YOLO dataset
│   │   └── yolo/
│   │       ├── dataset.yaml
│   │       ├── images/ (train, val)
│   │       └── labels/ (train, val)
│   │
│   ├── yolo_dataset/                          # Primary trained dataset (YOLO format)
│   │   ├── dataset.yaml                       # YOLO dataset config (train/val relative paths)
│   │   ├── preparation_report.json
│   │   ├── preparation_report.md
│   │   ├── images/
│   │   │   ├── train/                         # 1,412 training images containing plastic
│   │   │   └── val/                           # 341 validation images containing plastic
│   │   └── labels/
│   │       ├── train/                         # 1,412 label text files (YOLO normalized format)
│   │       ├── val/                           # 341 label text files
│   │       ├── train.cache                    # Ultralytics scan cache for training split
│   │       └── val.cache                      # Ultralytics scan cache for validation split
│   │
│   ├── training/                              # Model checkpoints and training metrics
│   │   ├── baseline-10ep/                     # Verified Primary Baseline (10 epochs, 640px)
│   │   │   ├── args.yaml                      # Exact hyperparameters used during training
│   │   │   ├── confusion_matrix.png           # Raw confusion matrix plot
│   │   │   ├── confusion_matrix_normalized.png# Normalized confusion matrix plot
│   │   │   ├── F1_curve.png                   # F1-confidence curve
│   │   │   ├── P_curve.png                    # Precision-confidence curve
│   │   │   ├── R_curve.png                    # Recall-confidence curve
│   │   │   ├── PR_curve.png                   # Precision-Recall curve (mAP@0.5)
│   │   │   ├── results.csv                    # Epoch-by-epoch loss & validation metrics
│   │   │   ├── results.png                    # Loss and accuracy progression graphs
│   │   │   ├── train_batch0.jpg               # Training mosaic samples with labels
│   │   │   ├── train_batch1.jpg
│   │   │   ├── train_batch2.jpg
│   │   │   ├── val_batch0_labels.jpg          # Ground truth validation batch
│   │   │   ├── val_batch0_pred.jpg            # Predicted validation batch
│   │   │   └── weights/
│   │   │       ├── best.pt                    # Best model weights (6.25 MB, mAP50=0.7941)
│   │   │       └── last.pt                    # Checkpoint from final epoch (6.25 MB)
│   │   │
│   │   ├── baseline-10ep-run2/                # Secondary reproducible run of baseline
│   │   ├── baseline-20ep/                     # 20-epoch extended training experiment
│   │   ├── smoke-test/                        # Fast 3-epoch CPU verification checkpoint
│   │   └── experiments/                       # Experiment comparison records
│   │       ├── comparison.md                  # Hyperparameter comparison table
│   │       └── comparison_report.md
│   │
│   ├── evaluation/                            # Standalone validation evaluation outputs
│   │   ├── baseline-10ep/
│   │   │   ├── evaluation_report.md           # Standalone benchmark summary
│   │   │   └── metrics.json                   # Machine-readable evaluation metrics
│   │   └── baseline-20ep/
│   │       ├── evaluation_report.md
│   │       └── metrics.json
│   │
│   ├── predictions/                           # Output inference predictions
│   │   ├── annotated_single.jpg               # Single image prediction test
│   │   ├── annotated_video.mp4                # Processed video stream
│   │   ├── baseline-10ep-video.mp4            # Benchmark test video
│   │   ├── predictions.json                   # Batch evaluation prediction results
│   │   ├── test-1.jpg ... test-20.jpg         # 20 batch validation predictions
│   │   └── web/                               # Media files generated via web interface
│   │       └── segmentation/                  # Persisted binary masks (PNG format)
│   │
│   └── sample_data/                           # Curated sample media for instant testing
│       ├── new_test.jpg                       # 1536x864 real-world aquatic test image
│       └── synthetic_test.mp4                 # 480x270 30-frame synthetic test video
│
├── docs/                                      # Project technical specifications & reports
│   ├── dataset.md                             # Dataset audit findings & category taxonomy
│   ├── experiment_plan.md                     # Systematic ML experiment design matrix
│   ├── model.md                               # Model selection rationale and specs
│   ├── model_evaluation.md                    # Detailed baseline evaluation analysis
│   └── module_implementation.md               # 4-Module technical specification & mapping
│
├── ml_pipeline/                               # Core Machine Learning & Image Processing Code
│   ├── __init__.py
│   ├── audit.py                               # Comprehensive COCO dataset integrity audit logic
│   ├── coco.py                                # COCO annotation parser & category utilities
│   ├── compare_experiments.py                 # Multi-experiment metric aggregator
│   ├── config.py                              # Environment and path resolution config
│   ├── evaluate.py                            # Standalone YOLO model validation script
│   ├── experiments_config.json                # Experiment hyperparameter definitions
│   ├── features.py                            # Geometric and color feature extractor (Module 2)
│   ├── inference.py                           # Single & batch image inference engine (Module 3)
│   ├── labels.py                              # Class label mappings & size threshold logic
│   ├── performance.py                         # Runtime latency and throughput tracker (Module 4)
│   ├── prepare.py                             # Legacy dataset preparation helper
│   ├── prepare_dataset.py                     # Primary COCO-to-YOLO dataset converter & box repair
│   ├── prepare_yolo.py                        # Alternative dataset conversion utility
│   ├── preprocessing.py                       # Modular image acquisition & CLAHE (Module 1)
│   ├── run_audit.py                           # CLI executable for running the dataset audit
│   ├── segmentation.py                        # Post-detection ROI classical segmentation (Module 2)
│   ├── train.py                               # YOLOv8 model training pipeline
│   └── video_inference.py                     # Sequential frame video inference pipeline (Module 3)
│
└── tests/                                     # Automated Pytest Suite (109 passing tests)
    ├── test_app.py                            # FastAPI endpoint & web route tests
    ├── test_audit.py                          # Dataset audit verification tests
    ├── test_coco.py                           # COCO parser tests
    ├── test_compare.py                        # Experiment comparison script tests
    ├── test_evaluate.py                       # Model evaluation script tests
    ├── test_features.py                       # Morphological feature extractor tests
    ├── test_inference.py                      # YOLO image inference engine tests
    ├── test_labels.py                         # Label mapping & category tests
    ├── test_performance.py                    # Runtime performance tracker tests
    ├── test_prepare_dataset.py                # Dataset preparation & bounding box repair tests
    ├── test_prepare_yolo.py                   # Alternative YOLO preparation tests
    ├── test_preprocessing.py                  # Module 1 image validation & CLAHE tests
    ├── test_segmentation.py                   # Module 2 ROI segmentation tests
    ├── test_train.py                          # Training pipeline configuration tests
    └── test_video.py                          # Video inference pipeline tests
```

### 3.2 Main Execution Files
- **Web Application & Dashboard:** [`app/main.py`](file:///c:/Projects/AquaGuard-AI/app/main.py) — Run with `python -m app.main`.
- **Image Inference Engine:** [`ml_pipeline/inference.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/inference.py) — Run with `python -m ml_pipeline.inference`.
- **Video Inference Engine:** [`ml_pipeline/video_inference.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/video_inference.py) — Run with `python -m ml_pipeline.video_inference`.
- **Image Preprocessing:** [`ml_pipeline/preprocessing.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/preprocessing.py) — Run with `python -m ml_pipeline.preprocessing`.
- **Dataset Preparation:** [`ml_pipeline/prepare_dataset.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/prepare_dataset.py) — Run with `python -m ml_pipeline.prepare_dataset`.
- **Model Training:** [`ml_pipeline/train.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/train.py) — Run with `python -m ml_pipeline.train`.
- **Model Evaluation:** [`ml_pipeline/evaluate.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/evaluate.py) — Run with `python -m ml_pipeline.evaluate`.

---

## 4. Dataset Information

### 4.1 Source and Origin
- **Source:** The **TrashCan 1.0 Dataset** (specifically the `material_version`), an open-access marine debris and underwater autonomous vehicle dataset gathered by the University of Minnesota and partners.
- **Original Format:** COCO format JSON annotation files (`instances_train_trashcan.json`, `instances_val_trashcan.json`) accompanied by directories of JPEG video-frame stills (`train/`, `val/`).

### 4.2 Raw Dataset Distribution (From Static Audit)
A complete, uncorrupted audit of the raw dataset is documented in [`artifacts/dataset_report.json`](file:///c:/Projects/AquaGuard-AI/artifacts/dataset_report.json) and [`artifacts/dataset_report.md`](file:///c:/Projects/AquaGuard-AI/artifacts/dataset_report.md):
- **Total Source Images:** 7,212 images (Train: 6,008; Val: 1,204).
- **Total Source Annotations:** 12,336 annotations (Train: 9,741; Val: 2,595).
- **Resolution Range:** 480x270 to 480x360 pixels.
- **Image Integrity:** 0 missing files, 0 corrupt files, 0 duplicate files.
- **Classes Present (16 categories):**
  `rov` (3,317 annotations), `trash_etc` (2,039), `trash_plastic` (1,864), `trash_metal` (1,126), `animal_fish` (764), `plant` (507), `trash_wood` (340), `animal_starfish` (398), `trash_fabric` (314), `animal_eel` (343), `animal_crab` (309), `animal_shells` (249), `animal_etc` (235), `trash_paper` (193), `trash_fishing_gear` (196), `trash_rubber` (142).
- **Class Imbalance:** Extreme in the raw multi-class format, with an imbalance ratio exceeding 23:1 (2,653 ROV annotations vs. 113 rubber in train).

### 4.3 Filtered & Prepared YOLO Dataset
For Task B (plastic detection), the dataset was converted into standard YOLO format by [`ml_pipeline/prepare_dataset.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/prepare_dataset.py):
- **Target Category:** COCO Category ID `14` (`trash_plastic`) mapped to YOLO Class `0` (`plastic`).
- **Images Containing Plastic:**
  - **Train Split:** 1,412 images with 1,490 plastic annotations.
  - **Validation Split:** 341 images with 374 plastic annotations.
  - **Total Dataset:** 1,753 images and 1,864 annotations.
- **Train / Validation Ratio:** 80.5% training / 19.5% validation (by image count).
- **Test Split:** The raw TrashCan dataset does not supply an independent test split; the 341-image validation split serves as the primary unseen benchmark.
- **Label Normalization:** Bounding box coordinates $[x_{\text{min}}, y_{\text{min}}, w, h]$ were converted to center-relative normalized values $[x_{\text{center}}, y_{\text{center}}, w, h] \in [0.0, 1.0]$.
- **Bounding Box Overflow Repair:** The static audit identified 248 annotations where bounding box coordinates exceeded image boundaries (e.g., $x+w > 480$). The preparation script repaired all 248 instances (204 train, 44 val) via clipping to image edges without discarding any annotations.

---

## 5. Data Preprocessing

The codebase includes an explicit set of implemented preprocessing techniques, along with planned or suggested techniques documented in project roadmaps.

### 5.1 Exact Preprocessing Techniques Implemented in Code

| Preprocessing Technique | Implementation File | Function / Class | Implementation Details & Purpose |
|---|---|---|---|
| **Bounding Box Boundary Clipping** | [`ml_pipeline/prepare_dataset.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/prepare_dataset.py) | `clip_bbox(bbox, img_w, img_h)` | Clips $[x, y, w, h]$ coordinates to image dimensions $[0, img\_w]$ and $[0, img\_h]$ to repair overflow annotations without dropping valid data. |
| **YOLO Coordinate Normalization** | [`ml_pipeline/prepare_dataset.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/prepare_dataset.py) | `coco_to_yolo(bbox, img_w, img_h, class_id=0)` | Transforms top-left COCO pixel coordinates into normalized center coordinates: $x_c = \frac{x+w/2}{W}$, $y_c = \frac{y+h/2}{H}$, $w_n = \frac{w}{W}$, $h_n = \frac{h}{H}$ clamped in $[0.0, 1.0]$. |
| **Image Integrity Validation** | [`ml_pipeline/preprocessing.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/preprocessing.py) | `validate_image_file(source)` | Checks file existence, validates extensions against allowlist, and executes PIL `verify()` and `load()` to catch corrupted images or truncated byte streams. |
| **Structural Metadata Extraction** | [`ml_pipeline/preprocessing.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/preprocessing.py) | `extract_image_metadata(source)` | Inspects raw input (file, PIL, or NumPy) to return width, height, channels, mode, format, aspect ratio, and file size in KB. |
| **Conservative Aquatic CLAHE Enhancement** | [`ml_pipeline/preprocessing.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/preprocessing.py) | `apply_clahe_enhancement(image_pil, clip_limit=2.0, grid_size=(8,8))` | Converts RGB to LAB color space via OpenCV, applies Contrast Limited Adaptive Histogram Equalization **exclusively to the L (luminance) channel**, and merges back to RGB. Enhances underwater/reflection contrast without distorting chromatic water hues. |
| **Aspect-Ratio Preserving Letterbox Resizing** | [`ml_pipeline/preprocessing.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/preprocessing.py) | `resize_with_aspect_ratio(image, target_size, preserve_aspect_ratio=True)` | Computes uniform scaling factor $\min(W_t/W_s, H_t/H_s)$, resizes using bilinear interpolation, and pads onto a neutral canvas. Prevents geometric distortion of floating objects. |
| **Noise Filtering (Denoising)** | [`ml_pipeline/preprocessing.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/preprocessing.py) | `preprocess_image(...)` | Applies a conservative PIL `ImageFilter.MedianFilter` ($k=3$) to suppress high-frequency water surface ripples and sensor noise without blurring plastic edges. |
| **Edge Sharpening** | [`ml_pipeline/preprocessing.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/preprocessing.py) | `preprocess_image(...)` | Uses PIL `ImageEnhance.Sharpness` (factor 1.5) to restore edge definition on soft boundaries. |
| **ROI Cropping for Post-Detection** | [`ml_pipeline/segmentation.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/segmentation.py) | `segment_detections(...)` | Slices detection bounding box rectangles from the original BGR frame with edge-clamping: $I_{\text{ROI}} = I[y_1:y_2, x_1:x_2]$. |
| **Adaptive Bimodal Foreground Segmentation** | [`ml_pipeline/segmentation.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/segmentation.py) | `segment_roi(roi_bgr, config)` | Converts ROI to grayscale, applies Gaussian smoothing ($k=5$), computes Otsu's optimal threshold ($\sigma_w^2(t)$), inspects border pixel polarity to invert masks when objects are bright-on-dark, and applies morphological opening/closing with elliptical structuring elements ($3\times 3$). |
| **Morphological Feature Extraction** | [`ml_pipeline/features.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/features.py) | `extract_region_features(roi_bgr, mask, bbox)` | Measures non-zero mask pixels, extracts principal outer contour using Green's theorem, and calculates isoperimetric compactness $\frac{4\pi A}{P^2}$, aspect ratio, extent $\frac{A_{\text{contour}}}{A_{\text{bbox}}}$, and solidity $\frac{A_{\text{contour}}}{A_{\text{hull}}}$. |
| **Color Vector Feature Extraction** | [`ml_pipeline/features.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/features.py) | `extract_region_features(...)` | Computes mean 3-channel RGB and HSV vectors over the segmented foreground pixels. |
| **Data Splitting** | [`ml_pipeline/prepare_dataset.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/prepare_dataset.py) | `main()` | Partitions the TrashCan JSON annotations into independent `train` (1,412 images) and `val` (341 images) subdirectories matching the source split structure. |

### 5.2 Preprocessing Techniques Only Suggested, Missing, or Deferred
- **Active Duplicate Image Removal:** Evaluated during audit (`audit.py` contains image hashing logic), but 0 duplicates were found in the dataset, so no live deduplication filter is applied during training.
- **Color Restoration via Dark Channel Prior (DCP):** Proposed in roadmap for deep underwater scenes, but not implemented to avoid distorting surface water reflections.
- **Synthetic Aquatic Augmentation (Water Glare / Turbidity Injection):** Documented in `PROJECT_SPEC.md` and `docs/model.md` as future improvements; currently training relies on default Ultralytics YOLOv8 augmentations (mosaic, horizontal flip, HSV shifts).

---

## 6. Model Development

### 6.1 Deep Learning Architecture
- **Base Architecture:** **Ultralytics YOLOv8-nano (`yolov8n.pt`)**.
- **Network Family:** Single-stage, anchor-free convolutional object detection network.
- **Backbone:** Modified CSPDarknet53 with C2f (Cross-Stage Partial with 2 convolutions) modules incorporating bottleneck residual connections.
- **Neck:** Path Aggregation Network (PANet) fusing feature maps across multiple scales (P3, P4, P5) to capture small, medium, and large debris.
- **Head:** Decoupled head separating bounding-box regression from object classification, utilizing anchor-free Task-Aligned Assigner.
- **Parameter Count:** Approximately 3.2 Million parameters (lightweight footprint: ~6.2 MB disk space).

### 6.2 Input and Output Dimensions
- **Input Dimension:** $640 \times 640 \times 3$ (RGB imagery, dynamically resized and letterboxed).
- **Output Dimensions:**
  - Bounding box coordinates: $[x_1, y_1, x_2, y_2]$ in absolute pixel coordinates.
  - Class index: $0$ (single class: `plastic`).
  - Confidence score: $p \in [0.0, 1.0]$.
  - Bounding box area: $W \times H$ (pixels$^2$).
  - Relative area: $\frac{W \times H}{W_{\text{image}} \times H_{\text{image}}}$.
  - Geometric size category: `small` ($<1\%$), `medium` ($1\%-5\%$), or `large` ($>5\%$).

### 6.3 Loss Functions and Optimization
- **Bounding Box Regression Loss:** Complete Intersection-over-Union (CIoU) loss combined with Distribution Focal Loss (DFL) to handle bounding box uncertainty.
- **Classification Loss:** Binary Cross-Entropy (BCE) loss.
- **Optimizer:** Automatic optimizer selection (`optimizer: auto` in Ultralytics, converging to SGD with momentum $0.937$ and weight decay $0.0005$).
- **Learning Rate Schedule:** Initial learning rate $\text{lr}_0 = 0.01$, final learning rate factor $\text{lrf} = 0.01$ with 3 warmup epochs.

### 6.4 Training Configuration (Baseline Checkpoint: `baseline-10ep`)
- **Dataset:** `artifacts/yolo_dataset/dataset.yaml`
- **Epochs:** 10
- **Batch Size:** 8
- **Image Size:** 640
- **Device:** CPU (`device: cpu`, deterministic mode enabled)
- **Workers:** 8
- **Data Augmentations:** Mosaic ($1.0$), horizontal flip ($0.5$), HSV-Hue shift ($0.015$), HSV-Saturation shift ($0.7$), HSV-Value shift ($0.4$). Mosaic augmentation was closed for the final epochs.
- **Total Training Duration:** 1 hour 26 minutes 21 seconds (5,181 seconds) on CPU.

### 6.5 Model Saving and Loading Procedures
- **Checkpoints Saved:**
  - Best validation weights: `artifacts/training/baseline-10ep/weights/best.pt` (6.25 MB)
  - Final epoch weights: `artifacts/training/baseline-10ep/weights/last.pt` (6.25 MB)
- **Loading Procedure:** Wrapped in `PlasticDetector` class in [`ml_pipeline/inference.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/inference.py):
  ```python
  from ultralytics import YOLO
  detector = YOLO("artifacts/training/baseline-10ep/weights/best.pt")
  results = detector.predict(source=image, conf=0.25, iou=0.45, device="cpu")
  ```

---

## 7. Implementation Status

| Component | Subsystem / File | Status | Technical Assessment |
|---|---|---|---|
| **Dataset Audit Engine** | `ml_pipeline/audit.py`, `run_audit.py` | **Completed** | Full static verification of COCO JSON annotations, file existence, aspect ratios, and bounding box validity. |
| **Dataset Preparation & Repair** | `ml_pipeline/prepare_dataset.py` | **Completed** | Converts COCO format to YOLO format, repairs out-of-bounds boxes, and normalizes coordinates. |
| **Image Preprocessing (Module 1)** | `ml_pipeline/preprocessing.py` | **Completed** | Validation, structural metadata extraction, aspect-ratio letterboxing, luminance CLAHE, denoising, sharpening. |
| **Post-Detection Segmentation (Module 2)** | `ml_pipeline/segmentation.py` | **Completed** | Classical ROI thresholding (Otsu), border polarity detection, morphological filtering, and mask persistence. |
| **Morphological Feature Extraction (Module 2)**| `ml_pipeline/features.py` | **Completed** | Calculates compactness, contour area, perimeter, extent, solidity, and mean RGB/HSV color vectors. |
| **YOLO Object Detection (Module 3)** | `ml_pipeline/inference.py` | **Completed** | Single-class YOLOv8n inference, structured JSON output, geometric size categorizer (`small`/`medium`/`large`). |
| **Video Stream Inference (Module 3)** | `ml_pipeline/video_inference.py` | **Completed** | Sequential video frame decoding, detection annotation overlay, FPS tracking, and MP4 re-encoding. |
| **Model Training Pipeline** | `ml_pipeline/train.py` | **Completed** | Automated Ultralytics training wrapper with consistency checks and artifact logging. |
| **Model Standalone Evaluation** | `ml_pipeline/evaluate.py` | **Completed** | Standalone validation against benchmark split, saving JSON and Markdown metric reports. |
| **Experiment Comparison Tool** | `ml_pipeline/compare_experiments.py` | **Completed** | Scans multiple training run directories and generates Markdown comparison matrices. |
| **Runtime Performance Telemetry (Module 4)** | `ml_pipeline/performance.py` | **Completed** | Tracks execution latency, detection counts, resolution, and equivalent throughput FPS without artificial benchmarks. |
| **REST API Server (Module 4)** | `app/main.py`, `app/schemas.py` | **Completed** | Asynchronous FastAPI endpoints (`/health`, `/model-info`, `/samples`, `/predict/image`, `/predict/video`). |
| **Web Dashboard UI (Module 4)** | `app/templates/index.html`, `app/static/` | **Completed** | Interactive browser interface with drag-and-drop inference, segmentation tab, mask previews, and video telemetry. |
| **Automated Test Suite** | `tests/` (15 test modules) | **Completed** | 109 automated tests passing across all components. |
| **Database Integration (PostgreSQL)** | Architectural Design | **Not Implemented** | Database schema and connection are designed in architecture documents but not wired into the application. |
| **Deep-Learning Semantic Segmentation** | Architectural Roadmap | **Not Implemented** | Post-detection classical segmentation is implemented; native end-to-end instance segmentation (YOLOv8-seg) is a planned upgrade. |
| **Task A: Scene Classification** | Architectural Roadmap | **Not Implemented** | Scene-level classification (e.g. water clarity/turbidity classification) is documented in specs but not trained. |
| **Docker & CI/CD Deployment** | Dockerfiles / Workflows | **Partially Completed**| Mentioned in architectural planning documents, but no `Dockerfile` or `.github/workflows/` currently exists in the repository. |

---

## 8. Results and Evaluation

All values documented below are extracted directly from verified project artifacts (`artifacts/evaluation/baseline-10ep/metrics.json` and `artifacts/training/baseline-10ep/results.csv`).

### 8.1 Primary Evaluation Benchmark (`baseline-10ep`)
- **Evaluation Split:** 341 images (374 ground-truth plastic instances).
- **Model Checkpoint:** `artifacts/training/baseline-10ep/weights/best.pt`
- **Evaluated Resolution:** 640px
- **Hardware Device:** CPU

| Evaluation Metric | Exact Measured Value | Percentage Representation |
|---|---|---|
| **Precision ($P$)** | **0.8344** | 83.44% |
| **Recall ($R$)** | **0.6765** | 67.65% |
| **mAP@0.5** | **0.7941** | 79.41% |
| **mAP@0.5:0.95** | **0.5490** | 54.90% |

### 8.2 Training & Validation Loss Progression (From `results.csv`)
| Epoch | Training Box Loss | Training Class Loss | Training DFL Loss | Validation Box Loss | Validation Class Loss | Validation DFL Loss | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | 1.4179 | 3.0543 | 1.4118 | 1.7171 | 2.9848 | 1.7656 | 0.4209 | 0.3957 | 0.3539 | 0.1890 |
| **2** | 1.5806 | 2.3775 | 1.5685 | 1.8453 | 2.4260 | 1.8099 | 0.5376 | 0.3957 | 0.4137 | 0.2255 |
| **3** | 1.5365 | 1.9639 | 1.5366 | 1.7836 | 2.0467 | 1.7974 | 0.7659 | 0.3673 | 0.5030 | 0.2808 |
| **4** | 1.4704 | 1.6828 | 1.5014 | 1.6819 | 1.9968 | 1.7469 | 0.6111 | 0.4663 | 0.5244 | 0.2777 |
| **5** | 1.4323 | 1.5407 | 1.4596 | 1.5218 | 1.7908 | 1.5303 | 0.5899 | 0.4626 | 0.5317 | 0.3195 |
| **6** | 1.3014 | 1.3253 | 1.3761 | 1.4696 | 1.5570 | 1.5359 | 0.7017 | 0.5597 | 0.6470 | 0.3945 |
| **7** | 1.2272 | 1.1544 | 1.2921 | 1.4454 | 1.4519 | 1.4839 | 0.6811 | 0.6364 | 0.6470 | 0.4097 |
| **8** | 1.1202 | 0.9962 | 1.2367 | 1.3375 | 1.2777 | 1.3911 | 0.7507 | 0.6922 | 0.7415 | 0.4864 |
| **9** | 1.0900 | 0.9328 | 1.2053 | 1.3031 | 1.1838 | 1.3551 | 0.8461 | 0.6760 | 0.7704 | 0.5055 |
| **10** | **1.0062** | **0.8202** | **1.1553** | **1.2042** | **1.1044** | **1.2949** | **0.8366** | **0.6685** | **0.7942** | **0.5490** |

### 8.3 Video Inference Benchmark Results
Evaluated on `artifacts/sample_data/synthetic_test.mp4`:
- **Input Video Specifications:** $480 \times 270$ resolution, 30 frames total.
- **Frames Processed:** 30 frames.
- **Total Detections Logged:** 30 objects detected.
- **Average Inference Latency:** ~127 ms per frame on CPU.
- **Overall Processing Throughput:** ~7.51 FPS on CPU.
- **Output Artifact:** `artifacts/predictions/baseline-10ep-video.mp4`

### 8.4 Existing Plots & Visualizations
The following plots are physically generated and stored in `artifacts/training/baseline-10ep/`:
- `confusion_matrix.png` & `confusion_matrix_normalized.png`: Demonstrates low background false-positive rate ($< 0.17$).
- `PR_curve.png`: Displays Precision-Recall trade-off curve across all confidence levels.
- `F1_curve.png`: Shows optimal F1 score peak around confidence threshold $0.40 - 0.50$.
- `results.png`: Graphs the downward loss curve and upward mAP progression across all 10 epochs.

---

## 9. Frontend and Backend

### 9.1 Backend Architecture
- **Framework:** FastAPI (`app/main.py`).
- **Communication Protocol:** Asynchronous HTTP/REST with JSON response payloads and multipart form uploads.
- **Static Media Serving:** StaticFiles mounted at `/static` (UI scripts and styles) and `/media` (annotated images, video outputs, binary masks).
- **Core API Endpoints:**
  - `GET /`: Serves the single-page HTML5 dashboard.
  - `GET /api/v1/health`: System health status, model load verification, and active compute device.
  - `GET /api/v1/model-info`: Active model metadata and verified baseline evaluation scores.
  - `GET /api/v1/samples`: Curated validation images and test video metadata for immediate browser demonstration.
  - `POST /api/v1/predict/image`: Accepts an image file upload or sample ID, applies optional metadata extraction, executes YOLO inference, triggers post-detection classical ROI segmentation and feature extraction, and returns structured JSON.
  - `POST /api/v1/predict/video`: Accepts video upload or sample video ID, decodes frames sequentially, overlays detections, encodes annotated video, and returns latency/FPS metrics.
  - Swagger Documentation: Automatically available at `/docs`, ReDoc at `/redoc`.

### 9.2 Frontend Architecture
- **Technology:** Vanilla HTML5, modern CSS3 (`app/static/css/style.css`), and modular JavaScript (`app/static/js/app.js`).
- **Implemented Views / Tabs:**
  1. **Image Detection Tab:** Drag-and-drop or file-picker upload, sample picker dropdown, interactive confidence ($0.05-1.0$) and IoU sliders, side-by-side display of original and annotated output images, detection table with size category badges, and image acquisition metadata card.
  2. **Segmentation & Features Tab:** Detailed cards for every detected plastic object showing cropped binary masks, contour area, compactness score, solidity, extent, and color swatches for extracted RGB and HSV color vectors.
  3. **Video Analysis Tab:** Video upload / sample selection, processing status indicator, real-time FPS throughput and latency metrics display, and direct HTML5 video playback of the annotated stream.
  4. **Model Baseline & Telemetry Tab:** Real-time health indicators, hardware device indicator, and verified benchmark cards (Precision, Recall, mAP@0.5, mAP@0.5:0.95).

### 9.3 Database & State Management
- No database client is active in `app/main.py`.
- Ephemeral in-memory execution paired with local disk persistence for media outputs in `artifacts/predictions/web/`.

---

## 10. Errors, Issues, and Technical Debt

### 10.1 Resolved Issues
- **Missing Python 3.14 Environment Packages:** When upgrading the Python environment to 3.14, `fastapi`, `pydantic`, `pytest`, `python-dotenv`, and `pyyaml` were initially uninstalled in the global interpreter. These have all been installed, and all 109 unit tests pass cleanly.
- **Bounding Box Annotation Overflow:** 248 bounding box annotations in the raw TrashCan dataset extended beyond image frame boundaries. These were corrected via `clip_bbox()` in `ml_pipeline/prepare_dataset.py`.

### 10.2 Existing Minor Warnings & Technical Debt
1. **Ultralytics Settings Permission Warning:**
   On Windows, Ultralytics attempts to write to `C:\Users\Harsha\AppData\Roaming\Ultralytics\settings.json`. In sandboxed terminal executions, this triggers `[Errno 13] Permission denied`. While non-fatal (Ultralytics falls back to in-memory defaults), it generates warning logs during initialization.
2. **FastAPI TestClient Deprecation Warning:**
   `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead.` This is an upstream library warning from Starlette/FastAPI that does not affect runtime execution.
3. **Frontend Tech Stack Variance:**
   Early architectural records (`DECISIONS.md`) planned a React + TypeScript frontend. The current working implementation uses a vanilla HTML5/CSS3/JavaScript dashboard served directly by FastAPI. While functional and dependency-free, it differs from the initial React specification.
4. **Missing Database Persistence:**
   The absence of PostgreSQL means past inference runs are not indexed in a queryable table; users cannot search historical detections across dates or filter by pollution severity index through an API endpoint.

---

## 11. Remaining Work

| Priority | Task Name | Component | Detailed Objective |
|---|---|---|---|
| **P0 (Immediate)** | **GPU Training Scale-Up** | `ml_pipeline/train.py` | Train YOLOv8n or YOLOv8s for 30–50 epochs on a CUDA GPU to improve recall beyond 0.6765 and boost mAP@0.5:0.95. |
| **P1 (High)** | **PostgreSQL Persistence Layer** | `app/db/` & `app/models.py` | Implement SQLAlchemy / SQLModel models and PostgreSQL database connections to persist detections, timestamps, and coordinates. |
| **P1 (High)** | **ONNX / TensorRT Export** | `ml_pipeline/inference.py` | Export trained weights (`best.pt`) to ONNX Runtime to improve CPU video throughput from ~7.5 FPS toward real-time (>20 FPS). |
| **P2 (Medium)** | **Multi-Class Marine Debris Expansion** | `ml_pipeline/prepare_dataset.py` | Expand taxonomy from single-class (`plastic`) to include other TrashCan classes (`trash_metal`, `trash_fishing_gear`, `trash_rubber`, `trash_wood`). |
| **P2 (Medium)** | **Trained Instance Segmentation** | `ml_pipeline/train.py` | Train a native YOLOv8-seg model using TrashCan segmentation polygons to replace post-detection classical ROI thresholding with end-to-end deep masks. |
| **P2 (Medium)** | **Containerization (Docker)** | Project Root | Create a multi-stage `Dockerfile` and `docker-compose.yml` orchestrating the FastAPI backend, static frontend, and PostgreSQL. |
| **P3 (Lower)** | **Environmental Pollution Index API** | `app/main.py` | Implement an analytical endpoint calculating the custom Pollution Severity Index based on debris count and area density. |
| **P3 (Lower)** | **React + TypeScript Frontend** | `frontend/` | Migrate the vanilla JS dashboard to React + TypeScript if complex client-side mapping or charting is required. |

---

## 12. Implementation Roadmap

```text
Phase 1: Performance Optimization & Edge Inference (Weeks 1-2)
  ├── 1.1 Export baseline `best.pt` to ONNX format (FP32 / FP16).
  ├── 1.2 Benchmark ONNX Runtime latency vs PyTorch CPU baseline.
  └── 1.3 Fine-tune YOLOv8n for 30-50 epochs on GPU with reflection augmentations.

Phase 2: Database Persistence & History Endpoints (Weeks 3-4)
  ├── 2.1 Set up PostgreSQL instance (local or containerized).
  ├── 2.2 Create SQLAlchemy models for Inferences, Detections, and Metrics.
  ├── 2.3 Wire up database sessions in `app/main.py`.
  └── 2.4 Add GET `/api/v1/history` and `/api/v1/analytics/pollution-index` endpoints.

Phase 3: Multi-Class Detection & End-to-End Segmentation (Weeks 5-6)
  ├── 3.1 Update `prepare_dataset.py` to extract 4 primary debris classes (Plastic, Metal, Fishing Gear, Other Trash).
  ├── 3.2 Train multi-class YOLOv8 model.
  └── 3.3 Train YOLOv8-seg model on polygon annotations to provide native deep-learning instance masks.

Phase 4: Production Containerization & CI/CD (Weeks 7-8)
  ├── 4.1 Write multi-stage Dockerfile for FastAPI backend.
  ├── 4.2 Write `docker-compose.yml` linking API service, PostgreSQL, and artifact volumes.
  └── 4.3 Configure GitHub Actions CI workflow to run the 109-test Pytest suite on PRs.
```

---

## 13. Final Technical Summary

### 13.1 What Has Been Completed
- **Dataset Audit & Conversion:** Comprehensive static audit of the 7,212-image TrashCan dataset, repairing 248 invalid bounding boxes and preparing 1,753 YOLO-formatted images for plastic waste localization.
- **Model Training:** Successfully trained a 10-epoch baseline YOLOv8-nano model on CPU, converging cleanly with complete loss and PR curves generated in `artifacts/training/baseline-10ep/`.
- **Verified Evaluation:** Rigorously benchmarked on 341 validation images, achieving **0.8344 Precision**, **0.6765 Recall**, **0.7941 mAP@0.5**, and **0.5490 mAP@0.5:0.95**.
- **Four Academic Modules Implemented:**
  - *Module 1:* Preprocessing, image validation, structural metadata extraction, and conservative LAB-luminance CLAHE contrast enhancement (`ml_pipeline/preprocessing.py`).
  - *Module 2:* Classical post-detection ROI segmentation using Otsu thresholding and morphological filtering with geometric and color feature extraction (`ml_pipeline/segmentation.py`, `ml_pipeline/features.py`).
  - *Module 3:* Single-class YOLO plastic waste detection and sequential video inference with geometric size categorization (`ml_pipeline/inference.py`, `ml_pipeline/video_inference.py`).
  - *Module 4:* Full asynchronous REST API (`app/main.py`) and interactive browser monitoring dashboard (`app/templates/index.html`) with real-time performance telemetry (`ml_pipeline/performance.py`).
- **Testing:** 109 automated unit and integration tests passing with 0 failures across the test suite.

### 13.2 What Is Currently Working
- The interactive web application runs smoothly at `http://localhost:8000`.
- Users can upload images or select preloaded validation samples to inspect bounding boxes, size tags, binary segmentation masks, and morphological/color metrics.
- Video processing handles MP4 feeds, annotating detections and outputting playable MP4 streams with frame throughput telemetry.
- All CLI utilities (`train.py`, `evaluate.py`, `inference.py`, `video_inference.py`, `preprocessing.py`) run as independent terminal commands.

### 13.3 What Preprocessing Is Actually Used
- **Active in Dataset Preparation:** Coordinate boundary clipping (`clip_bbox`) and $[0, 1]$ center normalization (`coco_to_yolo`).
- **Active in Module 1 Pipeline:** File format validation, PIL load verification, metadata extraction, optional aspect-ratio letterboxing, luminance CLAHE equalization, and median filter denoising.
- **Active in Module 2 Pipeline:** ROI sub-matrix slicing, Gaussian blurring, Otsu bimodal thresholding, border polarity inversion, morphological opening and closing, contour extraction, and RGB/HSV color vector computation.

### 13.4 What Algorithm / Model Is Used
- **Deep Learning Model:** Ultralytics YOLOv8-nano (`yolov8n.pt`), anchor-free single-stage object detector with CSPDarknet53 backbone, PANet feature pyramid neck, and decoupled detection head.
- **Classical Segmentation Algorithm:** Otsu's thresholding with adaptive polarity detection and morphological opening/closing operations.

### 13.5 What Needs to Be Implemented Next
1. Export model weights to **ONNX Runtime** to boost video processing throughput on CPU.
2. Scale up training to 30–50 epochs on a GPU to improve recall on partially submerged debris.
3. Wire up a **PostgreSQL** database to store historical detection records, GPS coordinates, and pollution index trends.
4. Add multi-class annotations and native instance segmentation masks (YOLOv8-seg).
