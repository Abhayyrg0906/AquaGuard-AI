# AquaGuard AI - Verified Working Environment & Configuration

This document records the verified Python environment, installed package versions, and environment variable configuration for **AquaGuard AI**.

---

## 1. Runtime Platform & Python Version

- **Operating System:** Windows 10/11 (AMD64 / PowerShell compatible)
- **Python Version:** `3.14.7` (64-bit)

---

## 2. Verified Dependency Versions

Confirmed via `pip freeze` in the active environment:

| Category | Package | Verified Version |
|---|---|---|
| **Deep Learning / Detection** | `ultralytics` | `8.4.215` |
| **Deep Learning Engine** | `torch` | `2.15.0` (CPU) |
| **Vision Utilities** | `torchvision` | `0.29.2` (CPU) |
| **Web Framework** | `fastapi` | `0.165.0` |
| **ASGI Server** | `uvicorn` | `0.54.0` |
| **Data Validation** | `pydantic` | `2.14.4` (`pydantic_core==2.50.5`) |
| **Multipart Uploads** | `python-multipart` | `0.0.34` |
| **Computer Vision** | `opencv-python` | `4.11.0.86` |
| **Image Handling** | `pillow` | `12.3.0` |
| **Numerical Computing** | `numpy` | `2.5.3` |
| **Environment Loading** | `python-dotenv` | `1.2.4` |
| **YAML Parsing** | `PyYAML` | `6.0.4` |
| **Automated Testing** | `pytest` | `9.2.0` |
| **ONNX Export & Runtime** | `onnx` / `onnxruntime` / `onnxslim` | `1.23.2` / `1.32.0` / `0.1.99` |

---

## 3. Environment Configuration & `YOLO_CONFIG_DIR`

### Project-Local Ultralytics Settings
On Windows, Ultralytics writes runtime settings (`Ultralytics/settings.json`) to `C:\Users\<USER>\AppData\Roaming\Ultralytics` by default, which can cause `[Errno 13] Permission denied` errors in restricted or sandboxed environments.

To guarantee consistent, permission-safe execution across all pipelines:
1. `.env.example` and local `.env` define:
   ```dotenv
   YOLO_CONFIG_DIR=./.ultralytics
   ```
2. [`ml_pipeline/config.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/config.py) automatically:
   - Loads `<project_root>/.env` using `python-dotenv` (`override=False`, preserving explicit CLI/shell overrides).
   - Resolves `YOLO_CONFIG_DIR` relative to the repository root (`BASE_DIR`) when a relative path is configured.
   - Creates the directory (`mkdir(parents=True, exist_ok=True)`) and exports the resolved path to `os.environ["YOLO_CONFIG_DIR"]` **before** importing `ultralytics` or loading any YOLO checkpoint.
3. `.ultralytics/` is listed in `.gitignore` so machine-local runtime settings are never tracked by Git.

### Consistent Initialization Across Entrypoints
`configure_environment()` and `ensure_yolo_config_dir()` run prior to `ultralytics` imports and `YOLO(...)` calls in:
- [`ml_pipeline/__init__.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/__init__.py)
- [`ml_pipeline/train.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/train.py)
- [`ml_pipeline/evaluate.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/evaluate.py)
- [`ml_pipeline/inference.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/inference.py)
- [`ml_pipeline/video_inference.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/video_inference.py)
- [`app/main.py`](file:///c:/Projects/AquaGuard-AI/app/main.py)

---

## 4. Environment Variables Reference

| Variable | Default / Example | Description |
|---|---|---|
| `YOLO_CONFIG_DIR` | `./.ultralytics` | Project-local writable directory for Ultralytics settings |
| `DEVICE` | `cpu` | Active inference device (`cpu`, `cuda`, `0`) |
| `DEFAULT_CONFIDENCE_THRESHOLD` | `0.25` | Default detection confidence threshold |
| `API_HOST` / `HOST` | `0.0.0.0` | FastAPI server bind address |
| `API_PORT` / `PORT` | `8000` | FastAPI server port |
| `AQUAGUARD_DATASET_ROOT` | `""` | External path to TrashCan COCO dataset (if running audit/prep) |
