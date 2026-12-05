# AquaGuard AI - YOLOv8n ONNX Optimization & CPU Benchmarking Report

This document details the Phase 2 export, runtime integration, accuracy validation, and CPU performance benchmarking of the **YOLOv8n** plastic waste detector using **ONNX Runtime** compared against the verified **PyTorch** baseline.

---

## 1. Export Procedure

The existing verified checkpoint (`artifacts/training/baseline-10ep/weights/best.pt`) was exported to ONNX format without retraining, altering preprocessing, or modifying the original `.pt` checkpoint directory.

### Export Utility
- **Module:** [`ml_pipeline/export_onnx.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/export_onnx.py)
- **Command:**
  ```powershell
  python -m ml_pipeline.export_onnx `
      --model "artifacts/training/baseline-10ep/weights/best.pt" `
      --output "artifacts/training/onnx/best.onnx" `
      --imgsz 640 `
      --opset 18
  ```
- **Export Details:**
  - Copies `best.pt` to a temporary directory before invoking `YOLO(...).export(format="onnx", imgsz=640, simplify=True, opset=18, device="cpu")` so `artifacts/training/baseline-10ep/weights/` stays untouched.
  - Graph simplified via `onnxslim==0.1.99` and validated via `onnx.checker.check_model()`.
  - Output Artifact: `artifacts/training/onnx/best.onnx`
  - **PyTorch Model Size:** `6,231,530` bytes (`5.94 MB`)
  - **ONNX Model Size:** `12,265,245` bytes (`11.70 MB`) *(larger on disk because weights are stored in FP32 and batch/fused graph constants are explicitly materialized without PyTorch zip compression).*

---

## 2. Installation Requirements

Verified compatible packages on **Python 3.14.7 (Windows 10/11 AMD64)**:
```powershell
pip install onnx onnxruntime onnxslim
```
| Package | Verified Version | Purpose |
|---|---|---|
| `onnx` | `1.23.2` | ONNX graph serialization & `onnx.checker` validation |
| `onnxruntime` | `1.32.0` | CPU inference via `CPUExecutionProvider` |
| `onnxslim` | `0.1.99` | Graph optimization & constant folding during export |

---

## 3. Model Architecture & ONNX Graph Specification

- **Base Architecture:** Ultralytics YOLOv8-nano (73 fused layers, 3,005,843 parameters, 8.1 GFLOPs).
- **Target Class:** Single-class plastic detection (`{0: 'plastic'}` preserved in ONNX `names` custom metadata).
- **Input Tensor:** `images` — Shape `[1, 3, 640, 640]`, `float32`, RGB channel order, normalized `[0.0, 1.0]`.
- **Output Tensor:** `output0` — Shape `[1, 5, 8400]`, `float32` (`[cx, cy, w, h, class_0_conf]` across 8,400 multi-scale anchors).
- **Standalone Inference Engine:** [`ml_pipeline/onnx_inference.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/onnx_inference.py) (`ONNXPlasticDetector`, `process_video_onnx`) replicates Ultralytics BGR-to-RGB letterbox preprocessing (`114` gray padding) and pure-NumPy class-aware Non-Maximum Suppression (NMS), returning the exact dictionary schema of [`ml_pipeline/inference.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/inference.py).

---

## 4. Benchmark Methodology

All measurements were executed on the same Windows workstation (**11th Gen Intel Core i7-1185G7 @ 3.00GHz**, CPU execution) via [`ml_pipeline/benchmark_onnx.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/benchmark_onnx.py), saving raw metrics to `artifacts/evaluation/onnx_benchmark.json`.

1. **Image Benchmark (25 Test Images):**
   - Inputs: `artifacts/sample_data/new_test.jpg` + 24 sorted validation images from `artifacts/yolo_dataset/images/val/`.
   - Identical preprocessing: Images were pre-letterboxed to `(640, 640, 3)` BGR in memory so disk I/O was excluded and both `PlasticDetector` and `ONNXPlasticDetector` received identical tensor dimensions.
   - Warm-up: **5 warm-up iterations** before timed measurements.
2. **Validation Dataset Accuracy (341 Images / 374 Instances):**
   - Evaluated via Ultralytics validator on `artifacts/yolo_dataset/dataset.yaml` at `imgsz=640`, `device="cpu"`.
   - Tested PyTorch default (`rect=True`), PyTorch fixed square (`rect=False`), and ONNX (`rect=False`).
3. **Video Benchmark (30 Frames):**
   - Source: `artifacts/sample_data/synthetic_test.mp4` (`480x270` @ `10.00 FPS`, 30 frames).
   - PyTorch output saved to `artifacts/predictions/benchmark_pytorch_video.mp4`.
   - ONNX output saved to `artifacts/predictions/benchmark_onnx_video.mp4`.

---

## 5. Results Tables

### 5.1 Image Inference Performance (25 Identical `640x640` Images, 5 Warm-Up Runs)

| Metric | PyTorch CPU (`best.pt`) | ONNX Runtime CPU (`best.onnx`) | Comparison |
|---|---:|---:|---|
| **Model File Size** | 5.94 MB | 11.70 MB | ONNX is 1.97× larger on disk |
| **Model Load Time** | 272.17 ms | **106.10 ms** | **ONNX is 2.57× faster to load** |
| **Average Inference Latency** | **94.41 ms** | 105.14 ms | PyTorch is 10.2% faster per image |
| **Median Inference Latency** | **88.33 ms** | 101.88 ms | PyTorch is 13.3% faster median |
| **Min / Max Latency** | 80.84 / 132.66 ms | 91.83 / 151.28 ms | — |
| **Image Throughput (FPS)** | **10.59 FPS** | 9.51 FPS | PyTorch +1.08 FPS |
| **Process RSS Memory Delta** | +182.10 MB | **+82.56 MB** | **ONNX uses 2.21× less RSS delta** |
| **Python Traced Peak Memory** | 85.83 MB | **13.18 MB** | **ONNX uses 6.51× less peak Python RAM** |
| **Total Detections (25 images)** | 23 | 23 | **100% identical** |
| **Average Confidence** | 0.6631 | 0.6631 | **0.00000 difference** |

### 5.2 Prediction Consistency (PyTorch vs. `ONNXPlasticDetector` at `640x640`)

| Consistency Metric | Measured Value |
|---|---|
| Exact Detection Count Agreement | **25 / 25 images (100.0%)** |
| Mean Matched Bounding Box IoU | **1.0000** |
| Mean Absolute Confidence Difference | **0.00000** |
| Max Absolute Confidence Difference | **0.00000** |

---

## 6. Validation Accuracy Comparison (341 Validation Images, 374 Instances)

| Model & Configuration | Input Padding Mode | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---:|---:|---:|---:|
| **PyTorch (`best.pt`, default)** | Rectangular (`rect=True`, `384x640`) | 0.8344 | 0.6765 | 0.7959 | 0.5492 |
| **PyTorch (`best.pt`, square)** | Square (`rect=False`, `640x640`) | 0.7267 | 0.7701 | 0.8035 | 0.5616 |
| **ONNX Runtime (`best.onnx`)** | Square (`rect=False`, `640x640`) | **0.7267** | **0.7701** | **0.8035** | **0.5616** |

### Explanation of Observed Metric Differences
- When evaluated with the **same square `640x640` input shape (`rect=False`)**, PyTorch and ONNX produce **identical metrics to four decimal places** (`Precision=0.7267`, `Recall=0.7701`, `mAP@0.5=0.8035`, `mAP@0.5:0.95=0.5616`), confirming zero quantization or numerical degradation during ONNX export.
- The difference between default PyTorch `val()` (`P=0.8344`, `R=0.6765`) and ONNX `val()` (`P=0.7267`, `R=0.7701`) occurs **strictly because Ultralytics defaults to `rect=True` for `.pt` checkpoints** (evaluating `480x270` images at `384x640`), whereas static-shape ONNX `[1, 3, 640, 640]` requires square `640x640` padding (`rect=False`), which shifts the optimal F1 confidence threshold along the Precision-Recall curve while slightly improving `mAP@0.5` (`+0.0076`) and `mAP@0.5:0.95` (`+0.0124`).

---

## 7. Video Inference FPS Comparison (`synthetic_test.mp4`, 30 Frames, `480x270`)

| Video Benchmark Metric | PyTorch (`process_video`) | ONNX Runtime (`process_video_onnx`) |
|---|---:|---:|
| **Effective Network Input Shape** | `384x640` (rectangular default) | `640x640` (static export shape) |
| **Frames Processed** | 30 | 30 |
| **Total Detections** | 30 | 30 |
| **Average Inference Latency / Frame** | **56.65 ms** | 70.74 ms |
| **Average Total Processing / Frame** | **59.13 ms** | 72.76 ms |
| **Total Execution Time** | **1.77 s** | 2.18 s |
| **Processing Throughput (FPS)** | **16.91 FPS** | 13.74 FPS |

---

## 8. Limitations

1. **Static `[1, 3, 640, 640]` Shape Overhead:** The exported ONNX model uses static `640x640` spatial dimensions. For wide aspect-ratio aquatic inputs (`480x270` in TrashCan / sample video), PyTorch's dynamic rectangular inference (`384x640`) computes 40% fewer pixels per forward pass (`16.91 FPS` vs `13.74 FPS` in video).
2. **CPU Kernel Speed on Intel AVX-512:** `torch==2.15.0+cpu` utilizes oneDNN/MKL-DNN kernels that slightly outperform default `onnxruntime==1.32.0` (`CPUExecutionProvider`) on 11th Gen Intel CPUs (`94.41 ms` vs `105.14 ms` even at identical `640x640` resolution).
3. **File Size:** `best.onnx` (`11.70 MB`) is ~2× larger on disk than `best.pt` (`5.94 MB`).

---

## 9. Recommendation

- **Keep PyTorch (`best.pt`) as the primary default inference backend** for standard CPU deployment in AquaGuard AI: it already achieves higher per-frame throughput (`10.59 FPS` vs `9.51 FPS` at `640x640`, and `16.91 FPS` vs `13.74 FPS` on `480x270` video with rectangular inference) and maintains a smaller checkpoint footprint (`5.94 MB`).
- **Use ONNX Runtime (`best.onnx` via `ONNXPlasticDetector`) when:**
  - Deploying in **lightweight/edge environments without PyTorch** (ONNX Runtime requires ~6.5× less Python peak memory and ~2.2× less RSS memory than loading full PyTorch).
  - **Fast cold-start initialization** is prioritized (`106.10 ms` ONNX load vs `272.17 ms` PyTorch load).
- **Next Step if Faster Intel CPU FPS is Needed:** Evaluate **OpenVINO** export (`format="openvino"`) or **INT8 static quantization**, or export ONNX with **dynamic input shapes** (`dynamic=True`) to avoid full `640x640` padding on `16:9` water-body video frames.
