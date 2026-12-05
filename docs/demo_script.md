# AquaGuard AI — Academic Project Demonstration Script

Estimated duration: **8–10 minutes**. Run the server before presenting:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` (and optionally `http://127.0.0.1:8000/docs` for Swagger API inspection).

---

## 1. Project Introduction & Objective
- **Problem:** Floating plastic pollution in rivers, canals, lakes, and coastal zones degrades aquatic ecosystems and is costly to monitor manually.
- **Objective:** Build an end-to-end computer vision monitoring prototype capable of detecting floating plastic waste in images and video streams, extracting quantitative visual descriptors from detected objects, and serving predictions cleanly through a FastAPI dashboard.
- **Scope Note:** Single-class `plastic` detector trained on CPU (`YOLOv8n`) with modular classical post-processing and configurable model comparison.

## 2. Dataset & Preprocessing (Module 1)
- **Dataset Source:** Filtered TrashCan underwater/aquatic debris imagery converted into YOLO format (`1,412` train images / `1,490` boxes; `341` validation images / `374` boxes).
- **Preprocessing (`ml_pipeline/preprocessing.py`):** Corrupt-file validation, structural metadata extraction (resolution, format, aspect ratio), LAB-space luminance CLAHE normalization for uneven water lighting, and aspect-preserving resizing.
- **Data Integrity Transparency:** Auditing revealed that `38` of `41` validation ROV video IDs overlapped training video sequences in TrashCan's original split. In Phase 4 we built a separate non-overlapping split (`artifacts/yolo_dataset_video_grouped/`, `0` shared video IDs) for future retraining while keeping the original training split untouched.

## 3. YOLOv8n Model Architecture (Module 3)
- **Backbone / Detector:** Ultralytics **YOLOv8n** (Nano) single-class (`0: plastic`) anchor-free object detector at `640×640` input resolution.
- **Post-Processing Geometry:** Detections are enriched with relative image area classification (`small` `< 1%`, `medium` `1–5%`, `large` `> 5%`) — explicitly noted as geometric descriptors rather than separate trained classes.
- **Environment & Deployment Configuration:** `YOLO_CONFIG_DIR=./.ultralytics` keeps Ultralytics configuration local to the project without permission warnings.

## 4. Otsu Segmentation & Feature Extraction (Module 2)
- Show **Module 2: Segmentation & Features** after running an image detection.
- Explain how bounding-box ROIs undergo **classical Otsu foreground thresholding + morphological filtering** (`ml_pipeline/segmentation.py`) to isolate debris masks and extract quantitative geometric shape metrics (mask area, contour area, aspect ratio, compactness, solidity, extent) and mean RGB color descriptors (`ml_pipeline/features.py`) without requiring pixel-level semantic ground truth.

## 5. Image Detection Demonstration (Live UI — Tab 1)
1. Confirm header badge reads `Model Online (CPU)` and `Original Baseline (Ep 10) • CPU`.
2. Select **Unseen Test Scene (`new_test.jpg`)** or upload a sample image; point out the immediate **Selected Input Preview**.
3. Leave checkpoint on **Original Baseline**, `conf=0.25`, `IoU=0.45`, click **Run Plastic Detection**.
4. Highlight detection count, latency, annotated box, table metrics, and Module 2 segmented mask card.
5. Demonstrate threshold/error behavior: slide **Confidence Threshold** to `0.95` and run again to show graceful **zero-detection handling**.

## 6. Video Detection & Object Tracking Demonstration (Live UI — Tab 3)
1. Switch to **Video Analysis** and confirm **Enable ByteTrack Object Tracking & Unique Counting** is checked.
2. Select **Synthetic Water Video (`synthetic_test.mp4`, 30 frames)**.
3. Show live CPU processing feedback banner (`aria-live`), then highlight the Phase 2 tracking summary: **Unique Objects (`1`)** vs **Frame Detections (`30`)**, **Active Tracks**, **Avg Duration (`3.00 s`)**, **Tracker (`ByteTrack`)**, object size distribution chips, annotated MP4 playback with persistent `ID 1` overlays, and the per-track details table (First Frame `1`, Last Frame `30`, Frames Tracked `30`).
4. Explain explicitly that ByteTrack IDs reflect frame-to-frame visual association rather than guaranteed physical identity.

## 7. Baseline vs Experiment B Comparison (Live UI — Tab 1, Tab 4, Tab 5)
1. Switch the **Model Checkpoint** dropdown from **Original Baseline** (`10 epochs`) to **Experiment B** (`17/30 epochs`, stopped early on CPU).
2. Switch to **Tab 5 (Module 4: Performance & Models)** to show how metrics update dynamically:
   - **Baseline (`10ep`):** Precision `0.8344`, Recall `0.6765`, `mAP@0.5` `0.7941` (`0.7959` rect), `mAP@0.5:0.95` `0.5490` (`0.5492` rect).
   - **Experiment B (`17ep`):** Precision `0.8595`, Recall `0.6979`, `mAP@0.5` `0.8191`, `mAP@0.5:0.95` `0.5543` (`rect=True`).
3. Re-run Image Detection on the unseen or validation sample with **Experiment B** at `conf=0.45`, then open **Tab 4 (Prediction History)** to compare logged Baseline vs Experiment B runs side-by-side (and demonstrate **Clear History**).
4. Explain engineering discipline: Experiment B improves small-object recall (`11` vs `19` missed small objects at `0.25`) but has more low-confidence false positives (`120` vs `89` at `conf=0.25`), so Baseline stays the default until retrained on the non-overlapping grouped split.

## 8. FastAPI & Dashboard Architecture
- Briefly display `http://127.0.0.1:8000/docs` showing `/api/v1/health`, `/api/v1/model-info`, `/api/v1/predict/image`, and `/api/v1/predict/video`.
- Point out input validation (HTTP `400` on unsupported/corrupt files or out-of-range thresholds) and automatic cleanup of temporary `upload_*` files.

## 9. Limitations & Future Improvements
- **Limitations:** Single `plastic` class; checkpoints trained on original TrashCan split with sequence overlap; CPU video throughput (`~9.9–16.8 FPS` on `480×270`) not yet real-time HD; Experiment B halted at Epoch 17/30.
- **Future Work:** Retrain cleanly on `artifacts/yolo_dataset_video_grouped/` with GPU acceleration, integrate `artifacts/training/onnx/best.onnx` in FastAPI for higher CPU FPS, and expand dataset taxonomy beyond single-class plastic.
