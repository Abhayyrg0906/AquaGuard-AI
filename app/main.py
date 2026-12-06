"""FastAPI backend application for AquaGuard-AI.

Provides REST API endpoints and web interface for floating plastic waste detection
in images and videos using the verified baseline YOLOv8 model, enhanced with
preprocessing metadata extraction and post-detection ROI segmentation.
"""

import os
import sys
import time
import uuid
import shutil
import json
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from ml_pipeline.security import (
    UploadTooLargeError,
    active_upload_guard,
    cleanup_stale_uploads,
    resolve_safe_sample_path,
    save_and_validate_upload,
    to_public_relative_path,
)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("aquaguard_app")

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
PREDICTIONS_DIR = PROJECT_ROOT / "artifacts" / "predictions" / "web"
SEGMENTATION_DIR = PREDICTIONS_DIR / "segmentation"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "artifacts" / "training" / "baseline-10ep" / "weights" / "best.pt"
FALLBACK_MODEL_PATH = PROJECT_ROOT / "yolov8n.pt"

# Ensure output directories exist
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
SEGMENTATION_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)

# Import schemas
from app.schemas import (
    DetectionItem,
    ImagePredictionResponse,
    VideoPredictionResponse,
    ModelInfoResponse,
    HealthResponse,
    SampleItem,
    SamplesResponse,
)

# Configure .env and writable YOLO_CONFIG_DIR before importing ML modules
from ml_pipeline.config import configure_environment, get_runtime_config

configure_environment()

# Import ML Pipeline modules safely
try:
    from ml_pipeline.inference import PlasticDetector
except ImportError:
    PlasticDetector = None
    logger.warning("PlasticDetector could not be imported from ml_pipeline.inference")

try:
    from ml_pipeline.video_inference import process_video
except ImportError:
    process_video = None
    logger.warning("process_video could not be imported from ml_pipeline.video_inference")

try:
    from ml_pipeline.preprocessing import extract_image_metadata
except ImportError:
    extract_image_metadata = None
    logger.warning("extract_image_metadata could not be imported from ml_pipeline.preprocessing")

try:
    from ml_pipeline.segmentation import segment_detections, SegmentationConfig
except ImportError:
    segment_detections = None
    SegmentationConfig = None
    logger.warning("segment_detections could not be imported from ml_pipeline.segmentation")


ALLOWED_SAMPLE_ROOTS = (
    PROJECT_ROOT / "artifacts" / "sample_data",
    PROJECT_ROOT / "artifacts" / "yolo_dataset",
    PROJECT_ROOT / "artifacts" / "yolo_dataset_video_grouped",
)

_STARTUP_CFG = get_runtime_config()
_IMAGE_SEMAPHORE = threading.BoundedSemaphore(value=_STARTUP_CFG["max_concurrent_inference"])
_VIDEO_SEMAPHORE = threading.BoundedSemaphore(value=_STARTUP_CFG["max_concurrent_video_jobs"])


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Handles production startup validation, stale temp cleanup, and clean shutdown."""
    cfg = get_runtime_config()
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    SEGMENTATION_DIR.mkdir(parents=True, exist_ok=True)
    removed = cleanup_stale_uploads(PREDICTIONS_DIR, max_age_seconds=cfg["upload_retention_seconds"])
    logger.info(
        "AquaGuard AI started | env=%s debug=%s device=%s model=%s max_img_mb=%d max_vid_mb=%d cleaned_stale=%d",
        cfg["api_env"],
        cfg["debug"],
        cfg["device"],
        cfg["active_model"],
        cfg["max_image_upload_mb"],
        cfg["max_video_upload_mb"],
        removed,
    )
    yield
    removed_shutdown = cleanup_stale_uploads(PREDICTIONS_DIR, max_age_seconds=0)
    logger.info("AquaGuard AI shutdown complete | cleaned_temp_uploads=%d", removed_shutdown)


_IS_PROD = _STARTUP_CFG["api_env"] == "production" and not _STARTUP_CFG["debug"]

# Initialize FastAPI application
app = FastAPI(
    title="AquaGuard AI",
    description="AI-Based Plastic Waste Detection in Water Bodies Using Computer Vision",
    version="1.0.0",
    docs_url=None if _IS_PROD else "/docs",
    redoc_url=None if _IS_PROD else "/redoc",
    openapi_url=None if _IS_PROD else "/openapi.json",
    lifespan=lifespan,
)

# Configure environment-driven CORS without insecure wildcard+credentials combination
_cors_origins = _STARTUP_CFG["cors_origins"]
_allow_creds = "*" not in _cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_allow_creds,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "Origin"],
)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    """Applies baseline HTTP security headers across UI, media, and API routes."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    if request.url.path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")
    return response

# Mount static and media directories
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

if PREDICTIONS_DIR.exists():
    app.mount("/media", StaticFiles(directory=str(PREDICTIONS_DIR)), name="media")


from ml_pipeline.analytics_export import (
    SESSION_STORE,
    generate_html_report,
    generate_session_json,
    generate_tracks_csv,
)
from ml_pipeline.config import (
    DEFAULT_MODEL_KEY,
    configure_environment,
    ensure_yolo_config_dir,
    get_active_model_spec,
    get_runtime_config,
    list_available_models,
    normalize_model_key,
    resolve_model_checkpoint,
    validate_threshold,
)


class ActiveHealthResponse(HealthResponse):
    """Extended health response exposing active checkpoint and threshold configuration."""
    active_model_key: str = DEFAULT_MODEL_KEY
    default_confidence: float = 0.25
    default_iou: float = 0.45


class ActiveModelInfoResponse(ModelInfoResponse):
    """Extended model metadata response exposing registry availability and defaults."""
    active_model_key: str = DEFAULT_MODEL_KEY
    default_confidence: float = 0.25
    default_iou: float = 0.45
    notes: Optional[str] = None
    available_models: List[Dict[str, Any]] = []


class ActiveImagePredictionResponse(ImagePredictionResponse):
    """Extended image prediction response recording checkpoint and thresholds used."""
    model_key: Optional[str] = None
    model_path: Optional[str] = None
    confidence_threshold: Optional[float] = None
    iou_threshold: Optional[float] = None


class ActiveVideoPredictionResponse(VideoPredictionResponse):
    """Extended video prediction response recording checkpoint, source, codec, tracking, and thresholds."""
    source: Optional[str] = None
    model_key: Optional[str] = None
    model_path: Optional[str] = None
    confidence_threshold: Optional[float] = None
    iou_threshold: Optional[float] = None
    video_codec: Optional[str] = None
    tracking_enabled: bool = True
    tracker_name: str = "bytetrack"
    total_unique_objects: int = 0
    total_frame_detections: int = 0
    active_tracks: int = 0
    peak_concurrent_tracks: int = 0
    average_track_duration_s: float = 0.0
    average_tracking_time_ms: float = 0.0
    size_distribution: Dict[str, int] = {"small": 0, "medium": 0, "large": 0}
    unique_size_distribution: Dict[str, int] = {"small": 0, "medium": 0, "large": 0}
    track_statistics: List[Dict[str, Any]] = []
    session_id: Optional[str] = None
    video_metadata: Optional[Dict[str, Any]] = None
    frame_timeline: List[Dict[str, Any]] = []
    video_analytics: Optional[Dict[str, Any]] = None


def _identify_model_meta(resolved_path: Path) -> Dict[str, Any]:
    """Matches a resolved checkpoint path to registry metadata or returns baseline/custom fallback."""
    resolved_norm = resolved_path.resolve()
    catalog = list_available_models()
    for key, entry in catalog.items():
        if Path(entry["resolved_path"]).resolve() == resolved_norm:
            return dict(entry)

    default_norm = DEFAULT_MODEL_PATH.resolve()
    if resolved_norm == default_norm or resolved_norm == FALLBACK_MODEL_PATH.resolve():
        return dict(catalog[DEFAULT_MODEL_KEY])

    return {
        "key": "custom",
        "label": f"Custom Checkpoint ({resolved_path.name})",
        "model_name": "YOLOv8n (Custom)",
        "training_epochs": 10,
        "image_size": 640,
        "precision": 0.0,
        "recall": 0.0,
        "map50": 0.0,
        "map50_95": 0.0,
        "metrics_type": "Custom Checkpoint",
        "notes": "Custom checkpoint selected via configuration or request parameter.",
    }


def resolve_model_path(custom_path: Optional[str] = None) -> Path:
    """Resolves active model checkpoint via configuration registry with safe fallbacks."""
    if custom_path:
        resolved, _ = resolve_model_checkpoint(custom_path)
        return resolved

    env_path = os.getenv("AQUAGUARD_MODEL_PATH", "").strip()
    env_key = normalize_model_key(os.getenv("AQUAGUARD_MODEL", DEFAULT_MODEL_KEY)) or DEFAULT_MODEL_KEY

    # If explicitly configured for Experiment B or a custom path, enforce exact resolution
    if env_path or env_key != DEFAULT_MODEL_KEY:
        resolved, _ = resolve_model_checkpoint()
        return resolved

    if DEFAULT_MODEL_PATH.exists() and DEFAULT_MODEL_PATH.is_file():
        return DEFAULT_MODEL_PATH

    if FALLBACK_MODEL_PATH.exists() and FALLBACK_MODEL_PATH.is_file():
        logger.warning(f"Baseline checkpoint not found at {DEFAULT_MODEL_PATH}. Using fallback {FALLBACK_MODEL_PATH}.")
        return FALLBACK_MODEL_PATH

    raise FileNotFoundError(
        f"No model checkpoint found at default path ({DEFAULT_MODEL_PATH}) or fallback ({FALLBACK_MODEL_PATH})."
    )


# -----------------------------------------------------------------------------
# Web Interface Route
# -----------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    """Serves the AquaGuard-AI interactive demo dashboard."""
    index_file = TEMPLATES_DIR / "index.html"
    if index_file.exists():
        with open(index_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(
        content="<h1>AquaGuard AI</h1><p>Demo interface template not found. Please verify app/templates/index.html exists.</p>",
        status_code=404
    )


# -----------------------------------------------------------------------------
# REST API Routes
# -----------------------------------------------------------------------------
@app.get("/api/v1/health", response_model=ActiveHealthResponse)
async def health_check():
    """Health check endpoint validating application status and model availability."""
    runtime_cfg = get_runtime_config()
    active_device = runtime_cfg["device"]
    model_loaded = False
    model_path_str = str(DEFAULT_MODEL_PATH).replace("\\", "/")
    active_model_key = runtime_cfg.get("active_model", DEFAULT_MODEL_KEY)

    try:
        resolved = resolve_model_path()
        model_loaded = resolved.exists()
        model_path_str = to_public_relative_path(resolved, PROJECT_ROOT)
        active_model_key = _identify_model_meta(resolved).get("key", active_model_key)
    except Exception:
        model_loaded = False
        model_path_str = to_public_relative_path(DEFAULT_MODEL_PATH, PROJECT_ROOT)

    return ActiveHealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_path=model_path_str,
        device=active_device.upper() if active_device.lower() == "cpu" else active_device,
        version="1.0.0",
        active_model_key=active_model_key,
        default_confidence=runtime_cfg["default_confidence_threshold"],
        default_iou=runtime_cfg["default_iou_threshold"],
    )


@app.get("/api/v1/ready")
async def readiness_check():
    """Readiness probe verifying runtime engines, model loadability, and writable temporary storage."""
    cfg = get_runtime_config()
    try:
        if PlasticDetector is None or process_video is None:
            raise RuntimeError("Inference engines are unavailable.")
        writable = PREDICTIONS_DIR.exists() and os.access(PREDICTIONS_DIR, os.W_OK)
        if not writable:
            raise OSError("Predictions directory is not writable.")
        resolved = resolve_model_path()
        # Verify the production checkpoint can actually be instantiated and cached cleanly
        PlasticDetector(
            model_path=resolved,
            confidence=cfg["default_confidence_threshold"],
            iou=cfg["default_iou_threshold"],
            device=cfg["device"],
        )
        return JSONResponse(
            status_code=200,
            content={
                "ready": True,
                "status": "ready",
                "environment": cfg["api_env"],
                "active_model_key": _identify_model_meta(resolved).get("key", DEFAULT_MODEL_KEY),
                "device": cfg["device"],
                "max_image_upload_mb": cfg["max_image_upload_mb"],
                "max_video_upload_mb": cfg["max_video_upload_mb"],
            },
        )
    except Exception:
        logger.warning("Readiness check failed: active model or runtime storage is unavailable")
        return JSONResponse(
            status_code=503,
            content={"ready": False, "status": "not_ready", "detail": "Model checkpoint or runtime engine is unavailable."},
        )


@app.get("/api/v1/model-info", response_model=ActiveModelInfoResponse)
async def get_model_info(model_key: Optional[str] = None):
    """Returns metadata and verified evaluation metrics for the active or requested model."""
    runtime_cfg = get_runtime_config()
    try:
        resolved = resolve_model_path(model_key)
        model_path_str = to_public_relative_path(resolved, PROJECT_ROOT)
        meta = _identify_model_meta(resolved)
    except Exception as exc:
        if model_key:
            raise HTTPException(status_code=400, detail="Requested model checkpoint is unavailable or invalid.")
        model_path_str = to_public_relative_path(DEFAULT_MODEL_PATH, PROJECT_ROOT)
        meta = dict(list_available_models()[DEFAULT_MODEL_KEY])

    catalog_items = [
        {
            "key": item["key"],
            "label": item["label"],
            "model_name": item["model_name"],
            "training_epochs": item["training_epochs"],
            "precision": item["precision"],
            "recall": item["recall"],
            "map50": item["map50"],
            "map50_95": item["map50_95"],
            "metrics_type": item["metrics_type"],
            "is_default": item["is_default"],
            "available": item["available"],
            "relative_path": item["relative_path"],
            "notes": item["notes"],
        }
        for item in list_available_models().values()
    ]

    active_device = runtime_cfg["device"]
    device_display = active_device.upper() if active_device.lower() == "cpu" else active_device

    return ActiveModelInfoResponse(
        model_name=meta.get("model_name") or "YOLOv8n",
        training_epochs=meta.get("training_epochs") or 10,
        image_size=meta.get("image_size") or 640,
        device=device_display,
        precision=meta.get("precision") if meta.get("precision") is not None else 0.0,
        recall=meta.get("recall") if meta.get("recall") is not None else 0.0,
        map50=meta.get("map50") if meta.get("map50") is not None else 0.0,
        map50_95=meta.get("map50_95") if meta.get("map50_95") is not None else 0.0,
        metrics_type=meta.get("metrics_type") or "Baseline Evaluation (10 Epochs)",
        model_path=model_path_str,
        active_model_key=meta.get("key", DEFAULT_MODEL_KEY),
        default_confidence=runtime_cfg["default_confidence_threshold"],
        default_iou=runtime_cfg["default_iou_threshold"],
        notes=meta.get("notes"),
        available_models=catalog_items,
    )


@app.get("/api/v1/samples", response_model=SamplesResponse)
async def get_samples():
    """Returns curated sample images and videos available for testing."""
    samples: List[SampleItem] = []

    # Check for sample video
    sample_video = PROJECT_ROOT / "artifacts" / "sample_data" / "synthetic_test.mp4"
    if sample_video.exists():
        samples.append(SampleItem(
            id="sample_video_1",
            name="Synthetic Water Body Video",
            type="video",
            path=str(sample_video.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            description="Simulated aquatic video with floating plastic bottles and debris."
        ))

    # Check for unseen sample test image
    sample_new_test = PROJECT_ROOT / "artifacts" / "sample_data" / "new_test.jpg"
    if sample_new_test.exists():
        samples.append(SampleItem(
            id="sample_image_unseen",
            name="Unseen Test Scene (new_test.jpg)",
            type="image",
            path=str(sample_new_test.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            description="Unseen aquatic scene with floating plastic waste."
        ))

    # Check for sample validation images
    val_images_dir = PROJECT_ROOT / "artifacts" / "yolo_dataset" / "images" / "val"
    if val_images_dir.exists():
        val_images = list(val_images_dir.glob("*.jpg"))[:5]
        for idx, img_p in enumerate(val_images, start=1):
            samples.append(SampleItem(
                id=f"sample_image_{idx}",
                name=f"Validation Sample {idx} ({img_p.name})",
                type="image",
                path=str(img_p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                description=f"Real water surface scene from validation split: {img_p.name}"
            ))

    return SamplesResponse(samples=samples)


@app.get("/api/v1/samples/{sample_id}/preview")
async def preview_sample(sample_id: str):
    """Serves a curated sample image or video file for client-side dashboard preview."""
    samples_resp = await get_samples()
    matched = next((s for s in samples_resp.samples if s.id == sample_id), None)
    if not matched:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")
    sample_file = PROJECT_ROOT / matched.path
    if not sample_file.exists() or not sample_file.is_file():
        raise HTTPException(status_code=404, detail=f"Sample file missing on disk: {matched.path}")
    return FileResponse(path=sample_file)


@app.get("/api/v1/analytics-summary")
async def get_analytics_summary():
    """Returns authoritative evaluation, threshold calibration, ONNX benchmark, and split provenance artifacts."""
    import json

    eval_dir = PROJECT_ROOT / "artifacts" / "evaluation"

    def _read_json(path: Path) -> Optional[Dict[str, Any]]:
        if path.exists() and path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning(f"Failed to read analytics artifact {path}: {exc}")
        return None

    phase3 = _read_json(eval_dir / "phase3_comparison" / "comparison_summary.json")
    phase4_bench = _read_json(eval_dir / "phase4_benchmark.json")
    onnx_bench = _read_json(eval_dir / "onnx_benchmark.json")
    grouped_split = _read_json(eval_dir / "phase4_grouped_split_report.json")
    phase4_eval = _read_json(eval_dir / "phase4" / "phase4_evaluation_summary.json")

    return {
        "phase3_comparison": phase3,
        "phase4_calibration": phase4_bench.get("threshold_calibration") if phase4_bench else None,
        "calibration_disclaimer": phase4_bench.get("calibration_disclaimer") if phase4_bench else None,
        "onnx_benchmark": onnx_bench,
        "split_provenance": {
            "source_split": grouped_split.get("leakage_investigation", {}).get("source_split") if grouped_split else None,
            "grouped_split": grouped_split.get("grouped_split", {}).get("split_audit") if grouped_split else None,
        } if grouped_split else None,
        "phase4_evaluation": phase4_eval,
    }


@app.post("/api/v1/predict/image", response_model=ActiveImagePredictionResponse)
async def predict_image(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    sample_path: Optional[str] = Form(None),
    confidence: Optional[float] = Form(None),
    iou: Optional[float] = Form(None),
    model_path: Optional[str] = Form(None),
    model_key: Optional[str] = Form(None),
    enable_segmentation: bool = Form(True)
):
    """Executes plastic waste detection and optional post-detection segmentation on an image."""
    req_start_time = time.perf_counter()

    if PlasticDetector is None:
        raise HTTPException(status_code=500, detail="PlasticDetector inference engine is not available.")

    temp_input_path: Optional[Path] = None
    input_image_path: Optional[Path] = None
    runtime_cfg = get_runtime_config()

    try:
        eff_conf = validate_threshold(
            runtime_cfg["default_confidence_threshold"] if confidence is None else confidence,
            "confidence",
            default=runtime_cfg["default_confidence_threshold"],
        )
        eff_iou = validate_threshold(
            runtime_cfg["default_iou_threshold"] if iou is None else iou,
            "iou",
            default=runtime_cfg["default_iou_threshold"],
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        resolved_model = resolve_model_path(model_path or model_key)
        resolved_meta = _identify_model_meta(resolved_model)
    except (FileNotFoundError, ValueError, RuntimeError):
        raise HTTPException(status_code=400, detail="Requested model checkpoint is unavailable or invalid.")

    acquired = _IMAGE_SEMAPHORE.acquire(timeout=1.0)
    if not acquired:
        raise HTTPException(status_code=503, detail="Inference server is currently busy. Please retry shortly.")

    try:
        # 1. Resolve source image with extension, MIME, magic-byte & size validation
        if file is not None and file.filename:
            try:
                temp_input_path, source_name, _ = save_and_validate_upload(
                    file_obj=file.file,
                    filename=file.filename,
                    content_type=getattr(file, "content_type", None),
                    dest_dir=PREDICTIONS_DIR,
                    media_kind="image",
                    max_bytes=runtime_cfg["max_image_upload_bytes"],
                )
            except UploadTooLargeError as exc:
                raise HTTPException(status_code=413, detail=str(exc))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            input_image_path = temp_input_path

        elif sample_path:
            try:
                p = resolve_safe_sample_path(sample_path, PROJECT_ROOT, ALLOWED_SAMPLE_ROOTS)
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc))
            except FileNotFoundError:
                raise HTTPException(status_code=404, detail="Sample image path does not exist.")
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            input_image_path = p
            source_name = p.name

        elif sample_id:
            # Look up sample by ID
            samples_resp = await get_samples()
            matched = next((s for s in samples_resp.samples if s.id == sample_id and s.type == "image"), None)
            if not matched:
                raise HTTPException(status_code=404, detail=f"Sample image with id '{sample_id}' not found.")
            input_image_path = PROJECT_ROOT / matched.path
            source_name = input_image_path.name
        else:
            raise HTTPException(
                status_code=400,
                detail="No image provided. Please upload a file or select a sample image."
            )

        # 2. Extract image metadata and run inference inside active-upload protection
        with active_upload_guard(temp_input_path):
            image_meta = None
            if extract_image_metadata is not None and input_image_path.exists():
                try:
                    image_meta = extract_image_metadata(input_image_path)
                    if isinstance(image_meta, dict) and "source" in image_meta:
                        image_meta["source"] = source_name
                except Exception as e:
                    logger.warning(f"Metadata extraction failed: {e}")

            # 3. Initialize detector and run inference (Module 3)
            detector = PlasticDetector(
                model_path=resolved_model,
                confidence=eff_conf,
                iou=eff_iou,
                device=runtime_cfg["device"]
            )

            out_filename = f"annotated_{uuid.uuid4().hex[:8]}.jpg"
            annotated_output_path = PREDICTIONS_DIR / out_filename

            result = detector.annotate(
                source=input_image_path,
                output_path=annotated_output_path
            )

        raw_detections = result.get("detections", [])

        # 4. Perform post-detection ROI segmentation and feature extraction (Module 2)
        segmentation_results = None
        if enable_segmentation and segment_detections is not None and len(raw_detections) > 0:
            try:
                seg_cfg = SegmentationConfig(
                    method="otsu_morphology",
                    save_masks=True,
                    output_dir=SEGMENTATION_DIR
                )
                segmentation_results = segment_detections(
                    image_source=input_image_path,
                    detections=raw_detections,
                    config=seg_cfg
                )
            except Exception as e:
                logger.warning(f"Post-detection segmentation encountered an error, continuing without segmentation: {e}")
                segmentation_results = None

        # 5. Format response detections
        detections = [
            DetectionItem(
                class_id=d["class_id"],
                class_name=d["class_name"],
                confidence=d["confidence"],
                x1=d["x1"],
                y1=d["y1"],
                x2=d["x2"],
                y2=d["y2"],
                bbox_area=d.get("bbox_area"),
                relative_area=d.get("relative_area"),
                size_category=d.get("size_category")
            )
            for d in raw_detections
        ]

        detection_count = len(detections)
        message = (
            f"Successfully detected {detection_count} floating plastic waste object(s)."
            if detection_count > 0
            else "No floating plastic waste detected above the confidence threshold."
        )

        annotated_url = f"/media/{out_filename}"
        total_time_ms = round((time.perf_counter() - req_start_time) * 1000.0, 2)

        return ActiveImagePredictionResponse(
            status="success",
            source=source_name,
            image_width=result.get("image_width", 0),
            image_height=result.get("image_height", 0),
            detection_count=detection_count,
            detections=detections,
            inference_time_ms=result.get("inference_time_ms", 0.0),
            annotated_image_url=annotated_url,
            segmentation_results=segmentation_results,
            image_metadata=image_meta,
            total_processing_time_ms=total_time_ms,
            message=message,
            model_key=resolved_meta.get("key"),
            model_path=to_public_relative_path(resolved_model, PROJECT_ROOT),
            confidence_threshold=eff_conf,
            iou_threshold=eff_iou,
        )

    except HTTPException:
        raise
    except (FileNotFoundError, ValueError, OSError):
        raise HTTPException(status_code=400, detail="Invalid or unreadable image file.")
    except Exception:
        logger.exception("Error processing image prediction")
        raise HTTPException(status_code=500, detail="Internal server error during image inference.")
    finally:
        _IMAGE_SEMAPHORE.release()
        if temp_input_path is not None and temp_input_path.exists():
            temp_input_path.unlink(missing_ok=True)


@app.post("/api/v1/predict/video", response_model=ActiveVideoPredictionResponse)
async def predict_video(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    sample_path: Optional[str] = Form(None),
    confidence: Optional[float] = Form(None),
    iou: Optional[float] = Form(None),
    model_path: Optional[str] = Form(None),
    model_key: Optional[str] = Form(None),
    enable_tracking: bool = Form(True),
):
    """Executes plastic waste detection on an uploaded video or sample video."""
    if process_video is None:
        raise HTTPException(status_code=500, detail="Video inference engine is not available.")

    temp_input_path: Optional[Path] = None
    input_video_path: Optional[Path] = None
    runtime_cfg = get_runtime_config()

    try:
        eff_conf = validate_threshold(
            runtime_cfg["default_confidence_threshold"] if confidence is None else confidence,
            "confidence",
            default=runtime_cfg["default_confidence_threshold"],
        )
        eff_iou = validate_threshold(
            runtime_cfg["default_iou_threshold"] if iou is None else iou,
            "iou",
            default=runtime_cfg["default_iou_threshold"],
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        resolved_model = resolve_model_path(model_path or model_key)
        resolved_meta = _identify_model_meta(resolved_model)
    except (FileNotFoundError, ValueError, RuntimeError):
        raise HTTPException(status_code=400, detail="Requested model checkpoint is unavailable or invalid.")

    acquired = _VIDEO_SEMAPHORE.acquire(timeout=1.0)
    if not acquired:
        raise HTTPException(status_code=503, detail="Video processing capacity reached. Please retry shortly.")

    try:
        # 1. Resolve source video with extension, MIME, magic-byte & size validation
        if file is not None and file.filename:
            try:
                temp_input_path, source_name, _ = save_and_validate_upload(
                    file_obj=file.file,
                    filename=file.filename,
                    content_type=getattr(file, "content_type", None),
                    dest_dir=PREDICTIONS_DIR,
                    media_kind="video",
                    max_bytes=runtime_cfg["max_video_upload_bytes"],
                )
            except UploadTooLargeError as exc:
                raise HTTPException(status_code=413, detail=str(exc))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            input_video_path = temp_input_path

        elif sample_path:
            try:
                p = resolve_safe_sample_path(sample_path, PROJECT_ROOT, ALLOWED_SAMPLE_ROOTS)
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc))
            except FileNotFoundError:
                raise HTTPException(status_code=404, detail="Sample video path does not exist.")
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            input_video_path = p
            source_name = p.name

        elif sample_id:
            samples_resp = await get_samples()
            matched = next((s for s in samples_resp.samples if s.id == sample_id and s.type == "video"), None)
            if not matched:
                raise HTTPException(status_code=404, detail=f"Sample video with id '{sample_id}' not found.")
            input_video_path = PROJECT_ROOT / matched.path
            source_name = input_video_path.name
        else:
            raise HTTPException(
                status_code=400,
                detail="No video provided. Please upload a video or select a sample."
            )

        # 2. Run video inference pipeline inside active-upload protection
        out_filename = f"annotated_video_{uuid.uuid4().hex[:8]}.mp4"
        annotated_video_path = PREDICTIONS_DIR / out_filename

        with active_upload_guard(temp_input_path):
            metrics = process_video(
                model_path=str(resolved_model),
                source_path=str(input_video_path),
                output_path=str(annotated_video_path),
                confidence=eff_conf,
                iou=eff_iou,
                device=runtime_cfg["device"],
                enable_tracking=enable_tracking,
            )

        output_video_url = f"/media/{out_filename}"
        frames_processed = metrics.get("frames_processed", 0)
        total_detections = metrics.get("total_detections", 0)
        total_unique = metrics.get("total_unique_objects", 0)
        tracking_on = bool(metrics.get("tracking_enabled", enable_tracking))

        if frames_processed > 0 and tracking_on:
            message = (
                f"Successfully processed {frames_processed} frames with {total_unique} unique tracked "
                f"object(s) across {total_detections} frame-level detections."
            )
        elif frames_processed > 0:
            message = f"Successfully processed {frames_processed} frames with {total_detections} total plastic detections."
        else:
            message = "Video processing completed with 0 frames processed."

        saved_session = SESSION_STORE.save_session(
            {
                "source": source_name,
                "model_key": resolved_meta.get("key"),
                "model_label": resolved_meta.get("label"),
                "confidence_threshold": eff_conf,
                "iou_threshold": eff_iou,
                "video_codec": metrics.get("video_codec"),
                "video_metadata": metrics.get("video_metadata"),
                "tracking_enabled": tracking_on,
                "tracker_name": metrics.get("tracker_name", "bytetrack" if tracking_on else "none"),
                "frames_processed": frames_processed,
                "total_frame_detections": metrics.get("total_frame_detections", total_detections),
                "total_unique_objects": total_unique,
                "active_tracks": metrics.get("active_tracks", 0),
                "peak_concurrent_tracks": metrics.get("peak_concurrent_tracks", metrics.get("active_tracks", 0)),
                "average_track_duration_s": metrics.get("average_track_duration_s", 0.0),
                "processing_fps": metrics.get("processing_fps", 0.0),
                "average_inference_time_ms": metrics.get("average_inference_time_ms", 0.0),
                "average_processing_time_ms": metrics.get("average_processing_time_ms", 0.0),
                "average_tracking_time_ms": metrics.get("average_tracking_time_ms", 0.0),
                "total_processing_time_s": metrics.get("total_processing_time_s", 0.0),
                "size_distribution": metrics.get("size_distribution", {"small": 0, "medium": 0, "large": 0}),
                "unique_size_distribution": metrics.get("unique_size_distribution", {"small": 0, "medium": 0, "large": 0}),
                "track_statistics": metrics.get("track_statistics", []),
                "frame_timeline": metrics.get("frame_timeline", []),
                "output_video_url": output_video_url,
            }
        )

        return ActiveVideoPredictionResponse(
            status="success",
            frames_processed=frames_processed,
            total_detections=total_detections,
            average_inference_time_ms=metrics.get("average_inference_time_ms", 0.0),
            average_processing_time_ms=metrics.get("average_processing_time_ms", 0.0),
            total_processing_time_s=metrics.get("total_processing_time_s", 0.0),
            processing_fps=metrics.get("processing_fps", 0.0),
            output_video_url=output_video_url,
            message=message,
            source=source_name,
            model_key=resolved_meta.get("key"),
            model_path=to_public_relative_path(resolved_model, PROJECT_ROOT),
            confidence_threshold=eff_conf,
            iou_threshold=eff_iou,
            video_codec=metrics.get("video_codec"),
            tracking_enabled=tracking_on,
            tracker_name=saved_session["tracker_name"],
            total_unique_objects=total_unique,
            total_frame_detections=saved_session["total_frame_detections"],
            active_tracks=saved_session["active_tracks"],
            peak_concurrent_tracks=saved_session["peak_concurrent_tracks"],
            average_track_duration_s=saved_session["average_track_duration_s"],
            average_tracking_time_ms=saved_session["average_tracking_time_ms"],
            size_distribution=saved_session["size_distribution"],
            unique_size_distribution=saved_session["unique_size_distribution"],
            track_statistics=saved_session["track_statistics"],
            session_id=saved_session["session_id"],
            video_metadata=saved_session["video_metadata"],
            frame_timeline=saved_session["frame_timeline"],
            video_analytics=saved_session["analytics"],
        )

    except HTTPException:
        raise
    except (FileNotFoundError, ValueError, RuntimeError, OSError):
        raise HTTPException(status_code=400, detail="Invalid or unreadable video file.")
    except Exception:
        logger.exception("Error processing video prediction")
        raise HTTPException(status_code=500, detail="Internal server error during video inference.")
    finally:
        _VIDEO_SEMAPHORE.release()
        if temp_input_path is not None and temp_input_path.exists():
            temp_input_path.unlink(missing_ok=True)


def _resolve_video_session(session_id: str) -> Dict[str, Any]:
    """Resolves a stored video session cleanly with HTTP 400/404 validation."""
    try:
        return SESSION_STORE.get_session(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/v1/video/sessions/{session_id}/analytics")
async def get_video_session_analytics(session_id: str):
    """Returns sanitized analytics and tracking summary JSON for a completed video session."""
    session = _resolve_video_session(session_id)
    return JSONResponse(content=generate_session_json(session))


@app.get("/api/v1/video/sessions/{session_id}/export/csv")
async def export_video_tracks_csv(session_id: str):
    """Downloads per-track statistics as an RFC-4180 CSV file."""
    session = _resolve_video_session(session_id)
    csv_body = generate_tracks_csv(session)
    filename = f"aquaguard_tracks_{session['session_id']}.csv"
    return Response(
        content=csv_body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/v1/video/sessions/{session_id}/export/json")
async def export_video_session_json(session_id: str):
    """Downloads structured session analytics and tracking metadata as JSON."""
    session = _resolve_video_session(session_id)
    payload = generate_session_json(session)
    filename = f"aquaguard_analytics_{session['session_id']}.json"
    return Response(
        content=json.dumps(payload, indent=2),
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/v1/video/sessions/{session_id}/report")
async def download_video_session_report(session_id: str):
    """Downloads a self-contained HTML research summary report for the video session."""
    session = _resolve_video_session(session_id)
    html_report = generate_html_report(session)
    filename = f"aquaguard_report_{session['session_id']}.html"
    return HTMLResponse(
        content=html_report,
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


if __name__ == "__main__":
    import uvicorn
    runtime_cfg = get_runtime_config()
    port = int(os.environ.get("API_PORT", os.environ.get("PORT", runtime_cfg["api_port"])))
    host = os.environ.get("API_HOST", os.environ.get("HOST", runtime_cfg["api_host"]))
    logger.info(f"Starting AquaGuard-AI application server at http://{host}:{port}")
    uvicorn.run("app.main:app", host=host, port=port, reload=False)
