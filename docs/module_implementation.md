# AquaGuard AI - Academic Module Architecture & Implementation

AquaGuard AI is a computer vision and environmental intelligence platform engineered to detect, segment, and quantify macro-plastic pollution in aquatic environments (rivers, lakes, coastlines, and marine ecosystems).

---

## 1. Architecture Overview

AquaGuard AI bridges deep learning object detection with classical digital image processing, structured geometric analysis, and an interactive FastAPI environmental monitoring platform.

```
                    ┌────────────────────────────────────────────────────────┐
                    │                      Input Source                      │
                    │         (Aquatic Images / Drone Video Streams)         │
                    └───────────────────────────┬────────────────────────────┘
                                                │
                                                ▼
   ┌──────────────────────────────────────────────────────────────────────────────────────────┐
   │ Module 1: Water Body Image Acquisition and Preprocessing                                  │
   │ - Image Validation (Integrity, Extensions, Corrupt header checks)                        │
   │ - Metadata Extraction (Resolution, Channels, Mode, File size)                            │
   │ - Conservative Aquatic Enhancement (CLAHE L-channel equalization, aspect-preserving pad) │
   └────────────────────────────────────────────┬─────────────────────────────────────────────┘
                                                │
                                                ▼
   ┌──────────────────────────────────────────────────────────────────────────────────────────┐
   │ Module 3: Plastic Waste Detection & Single-Class Classification                          │
   │ - YOLOv8n Deep Learning Inference (Trained single class: 'plastic')                      │
   │ - Bounding Box Coordinate Normalization & Localization                                   │
   │ - Geometric Post-Processing Size Categorization (Small <1%, Medium 1-5%, Large >5%)       │
   └────────────────────────────────────────────┬─────────────────────────────────────────────┘
                                                │
                                                ▼
   ┌──────────────────────────────────────────────────────────────────────────────────────────┐
   │ Module 2: Post-Detection Plastic Waste Segmentation & Feature Extraction                 │
   │ - Detection ROI Extraction & BGR Matrix Slicing                                          │
   │ - Classical Foreground Segmentation (Otsu Thresholding + Morphological Open/Close)       │
   │ - Binary Mask Generation & Artifact Persistence (artifacts/segmentation/)                │
   │ - Morphological & Color Feature Vector Extraction (Area, Compactness, RGB/HSV vectors)  │
   └────────────────────────────────────────────┬─────────────────────────────────────────────┘
                                                │
                                                ▼
   ┌──────────────────────────────────────────────────────────────────────────────────────────┐
   │ Module 4: Environmental Monitoring Dashboard & Performance Evaluation                    │
   │ - Real-Time Dashboard (HTML5 / Vanilla CSS / Vanilla JS)                                 │
   │ - High-Throughput REST API (FastAPI + Pydantic v2 schemas)                               │
   │ - Performance & Latency Telemetry Tracking (ml_pipeline/performance.py)                  │
   │ - Multi-modal Analysis (Image prediction, Video stream telemetry, Batch jobs)            │
   └──────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Module-to-Code Mapping

| Academic Module | Core Components / Files | Key Responsibilities |
|---|---|---|
| **Module 1: Water Body Image Acquisition and Preprocessing** | [`ml_pipeline/preprocessing.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/preprocessing.py)<br>[`tests/test_preprocessing.py`](file:///c:/Projects/AquaGuard-AI/tests/test_preprocessing.py) | • Validates formats (`.jpg`, `.jpeg`, `.png`, `.webp`, etc.) and data integrity.<br>• Extracts structural image metadata.<br>• Applies conservative CLAHE enhancement in LAB color space.<br>• Aspect-ratio preserving resizing, denoising, and sharpening. |
| **Module 2: Plastic Waste Segmentation and Feature Extraction** | [`ml_pipeline/segmentation.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/segmentation.py)<br>[`ml_pipeline/features.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/features.py)<br>[`tests/test_segmentation.py`](file:///c:/Projects/AquaGuard-AI/tests/test_segmentation.py)<br>[`tests/test_features.py`](file:///c:/Projects/AquaGuard-AI/tests/test_features.py) | • Isolates detected plastic Regions of Interest (ROI).<br>• Classical binary mask generation (Otsu, adaptive thresholding, morphological opening/closing).<br>• Extracts geometric features (mask area, perimeter, aspect ratio, isoperimetric compactness, extent, solidity).<br>• Extracts mean RGB and HSV color vectors.<br>• Saves mask artifacts to `artifacts/segmentation/`. |
| **Module 3: Plastic Waste Detection and Classification** | [`ml_pipeline/inference.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/inference.py)<br>[`ml_pipeline/train.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/train.py)<br>[`ml_pipeline/evaluate.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/evaluate.py)<br>[`tests/test_inference.py`](file:///c:/Projects/AquaGuard-AI/tests/test_inference.py) | • Single-class YOLOv8n object detection engine (`plastic`).<br>• Structured metadata output (confidence, bbox coordinates, bounding box area, image-relative area).<br>• Geometric size classification (`small`, `medium`, `large`).<br>• Complete CLI for single and batch directory processing. |
| **Module 4: Environmental Monitoring Dashboard & Performance Evaluation** | [`app/main.py`](file:///c:/Projects/AquaGuard-AI/app/main.py)<br>[`app/schemas.py`](file:///c:/Projects/AquaGuard-AI/app/schemas.py)<br>[`ml_pipeline/performance.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/performance.py)<br>[`app/templates/index.html`](file:///c:/Projects/AquaGuard-AI/app/templates/index.html)<br>[`app/static/js/app.js`](file:///c:/Projects/AquaGuard-AI/app/static/js/app.js)<br>[`app/static/css/style.css`](file:///c:/Projects/AquaGuard-AI/app/static/css/style.css)<br>[`tests/test_app.py`](file:///c:/Projects/AquaGuard-AI/tests/test_app.py)<br>[`tests/test_performance.py`](file:///c:/Projects/AquaGuard-AI/tests/test_performance.py) | • Interactive web dashboard for system health, verified baseline metrics, image analysis, segmentation/feature inspection, and video telemetry.<br>• REST API endpoints (`/api/v1/health`, `/api/v1/model-info`, `/api/v1/predict/image`, `/api/v1/predict/video`, `/api/v1/system-status`, `/api/v1/performance-summary`).<br>• Lightweight runtime performance telemetry. |

---

## 3. Module Details & Methodologies

### Module 1: Water Body Image Acquisition and Preprocessing

Aquatic imagery frequently suffers from low contrast, non-uniform water reflections, turbidity, and suspended organic matter.

1. **Validation Pipeline**:
   - Verifies file existence, path safety, and supported extensions (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tif`, `.tiff`).
   - Validates PIL headers and decodes raw byte structures to catch corrupt files before model execution.
2. **Metadata Extraction**:
   - Structured extraction: image width, height, color channels, mode, aspect ratio, file size in bytes/KB, and data integrity flag.
3. **Conservative Aquatic Enhancement**:
   - **Luminance CLAHE**: Converts RGB to LAB color space, calculates adaptive histogram equalization exclusively on the L (luminance) channel with a clip limit of 2.0 and an 8x8 grid, and merges back with original chromatic A/B channels. This boosts underwater contrast without shifting natural water hues.
   - **Letterbox Resizing**: Scales the image to target dimensions while maintaining aspect ratio and centering on a clean neutral background canvas.
   - **Edge-Preserving Denoising**: Uses median filtering to suppress high-frequency water surface ripples without destroying plastic boundary definitions.

---

### Module 2: Post-Detection Segmentation and Feature Extraction

> [!IMPORTANT]
> **Technical Honesty Note**:
> The segmentation subsystem in AquaGuard AI is a **classical post-detection Region-of-Interest (ROI) segmentation** workflow, **not** an end-to-end deep learning instance/semantic segmentation network (such as Mask R-CNN or YOLOv8-seg). It runs classical thresholding and contour extraction on regions localized by the YOLO object detector.

#### Workflow:
1. **ROI Extraction**: For every detected plastic bounding box $(x_1, y_1, x_2, y_2)$, the sub-image $I_{\text{ROI}}$ is cropped.
2. **Foreground Segmentation**:
   - Convert $I_{\text{ROI}}$ to single-channel luminance.
   - Apply Gaussian smoothing kernel ($k=5$).
   - Run Otsu's optimal bimodal thresholding:
     $$\sigma_w^2(t) = q_1(t)\sigma_1^2(t) + q_2(t)\sigma_2^2(t)$$
   - Check border polarity: if border pixels are predominantly bright, invert polarity so debris is consistently represented as foreground (255) on dark background (0).
3. **Morphological Filtering**:
   - Morphological Opening ($\text{Erosion} \circ \text{Dilation}$) with elliptical kernel to prune water spray and edge spikes.
   - Morphological Closing ($\text{Dilation} \circ \text{Erosion}$) to seal interior voids and glare cavities.
4. **Feature Extraction**:
   - **Geometric Features**:
     - Bounding Box Dimensions: $\text{Width}, \text{Height}, \text{BBox Area}, \text{Aspect Ratio} = \frac{W}{H}$
     - Segmented Mask Area: Number of non-zero foreground pixels $\sum M(x, y)$
     - Contour Area ($A_c$) & Contour Perimeter ($P_c$) via Green's theorem contour integration
     - Isoperimetric Compactness:
       $$\text{Compactness} = \frac{4 \pi \cdot A_c}{P_c^2} \quad (\text{Circle} = 1.0, \text{Elongated/Irregular} \to 0.0)$$
     - Extent: $\frac{A_c}{\text{BBox Area}}$
     - Solidity: $\frac{A_c}{\text{Convex Hull Area}}$
   - **Color Metrics**: Mean RGB and mean HSV color vectors computed over the masked foreground pixels.
5. **Artifact Persistence**: Generated binary masks are stored with unique UUID hashes in `artifacts/segmentation/` and linked directly in the API response.

---

### Module 3: Plastic Waste Detection and Classification

AquaGuard AI uses a fine-tuned single-class YOLOv8n network for macro-plastic localization.

1. **Single-Class Architecture**:
   - Class ID: `0`
   - Class Name: `plastic`
   - All macro-debris (bottles, bags, cups, fragments, nets) are grouped under the unified `plastic` target class.
2. **Geometric Size Categorization**:
   To assist environmental clean-up logistics without misrepresenting classification capacity, bounding boxes are categorized geometrically based on relative image surface coverage:
   $$\text{Relative Area} = \frac{\text{BBox Area}}{\text{Image Width} \times \text{Image Height}}$$
   - **Small**: $\text{Relative Area} < 0.01$ ($< 1\%$ of image frame)
   - **Medium**: $0.01 \le \text{Relative Area} \le 0.05$ ($1\%$ to $5\%$ of image frame)
   - **Large**: $\text{Relative Area} > 0.05$ ($> 5\%$ of image frame)

> [!NOTE]
> The size category is a geometric post-processing descriptor based on bounding box geometry and is not a machine learning classification label.

---

### Module 4: Environmental Monitoring Dashboard & Performance Evaluation

1. **FastAPI Backend**:
   - Fully asynchronous endpoints with Pydantic v2 data models.
   - Error-isolated architecture: segmentation or feature extraction failures are caught gracefully and will never cause object detection or image response to fail.
2. **Web Dashboard**:
   - **System Status Card**: Real-time engine health, model weights path, execution device, and API status.
   - **Verified Baseline Metrics Card**: Displays measured validation benchmarks:
     - **Precision**: `0.8344`
     - **Recall**: `0.6765`
     - **mAP@0.5**: `0.7941`
     - **mAP@0.5:0.95**: `0.5490`
   - **Image Analysis**: Interactive drag-and-drop image upload, confidence/IoU parameter sliders, bounding box overlay renderer, detection table, and image metadata cards.
   - **Segmentation & Feature Inspector**: Dynamic card rendering generated binary mask previews, contour areas, compactness indicators, aspect ratios, and mean RGB/HSV color swatches for each detected plastic object.
   - **Video Telemetry**: Real-time video upload and processing reporting processed frames, detection counts, average latency, and throughput FPS.
3. **Runtime Performance Tracking**:
   - `ml_pipeline/performance.py` tracks inference latency and overall pipeline latency per request, calculating throughput equivalent FPS without executing redundant benchmark loops.

---

## 4. Current Limitations

1. **Single-Class Scope**: The detection model classifies all aquatic plastic debris under a single class (`plastic`). It does not distinguish specific polymer types (PET, HDPE, LDPE) or object subtypes (bottle vs. bag).
2. **Classical Segmentation Dependency on Contrast**: The post-detection segmentation uses classical computer vision (Otsu thresholding and morphological filtering). Highly transparent plastics or plastics with optical properties nearly identical to water background may produce partial masks.
3. **Bounding Box ROI Boundary**: Because classical segmentation operates on the bounding-box ROI, background pixels immediately surrounding the object are included in the sub-image, which can affect thresholding if illumination is non-uniform across the box.
4. **CPU Throughput**: On standard x86 CPU architectures, video throughput operates at ~7.16–7.51 FPS. Real-time 30+ FPS processing requires hardware acceleration (GPU / ONNX Runtime / TensorRT).

---

## 5. Future Improvements

1. **Trained Instance Segmentation**: Train a native YOLOv8-seg or Mask R-CNN network on annotated aquatic polygon datasets to replace classical post-detection thresholding with deep semantic masks.
2. **Multi-Class Taxonomic Hierarchy**: Expand annotations to support sub-class categories (plastic bottle, plastic bag, polystyrene foam, fishing gear, microplastics).
3. **Underwater Color Restoration (UW-Enhance)**: Integrate physics-based dark channel prior (DCP) or lightweight underwater image restoration GANs for deep-water marine surveys.
4. **Edge Hardware Optimization**: Export model weights to OpenVINO, TensorRT, and ONNX formats for edge deployment on autonomous surface vessels (ASVs) and solar-powered buoys.
