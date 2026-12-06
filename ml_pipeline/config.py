"""Centralized environment and configuration management for AquaGuard AI.

Handles deterministic `.env` loading from the project root and configures a
project-local writable directory for Ultralytics (`YOLO_CONFIG_DIR`) before
`ultralytics` is imported anywhere in training, evaluation, inference, or API.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from dotenv import load_dotenv

# Base project root directory (resolved dynamically, no user-specific paths)
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = BASE_DIR / ".env"
DEFAULT_YOLO_CONFIG_DIR = BASE_DIR / ".ultralytics"


def load_project_env(
    env_path: Optional[Union[str, Path]] = None,
    override: bool = False,
) -> bool:
    """Loads environment variables from the project `.env` file if it exists.

    Args:
        env_path: Optional custom path to a `.env` file. Defaults to `<project_root>/.env`.
        override: Whether to override existing process environment variables.
            Defaults to False so explicit CLI/shell variables take precedence.

    Returns:
        True if a `.env` file was found and loaded, False otherwise.
    """
    target_env = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    if not target_env.is_absolute():
        target_env = (BASE_DIR / target_env).resolve()

    if target_env.exists() and target_env.is_file():
        return bool(load_dotenv(dotenv_path=target_env, override=override))
    return False


def resolve_yolo_config_dir(config_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolves the project-local Ultralytics settings directory path.

    Relative paths (such as `./.ultralytics` from `.env`) are resolved relative
    to the repository root (`BASE_DIR`) for consistent Windows/POSIX execution.
    """
    if config_dir is not None and str(config_dir).strip():
        raw_value = str(config_dir).strip()
    else:
        raw_value = os.getenv("YOLO_CONFIG_DIR", "").strip()

    if not raw_value:
        return DEFAULT_YOLO_CONFIG_DIR

    candidate = Path(raw_value).expanduser()
    if not candidate.is_absolute():
        candidate = BASE_DIR / candidate
    return candidate.resolve()


def ensure_yolo_config_dir(config_dir: Optional[Union[str, Path]] = None) -> Path:
    """Creates the Ultralytics config directory if missing and sets YOLO_CONFIG_DIR.

    Must be called before importing `ultralytics` or instantiating `YOLO(...)`
    so Ultralytics writes `Ultralytics/settings.json` inside the writable
    project-local folder instead of restricted user AppData locations.
    """
    yolo_dir = resolve_yolo_config_dir(config_dir)
    yolo_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(yolo_dir)
    return yolo_dir


from pathlib import Path
from typing import Optional

DEFAULT_MODEL_KEY = "baseline"

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "baseline": {
        "key": "baseline",
        "label": "Original Baseline (YOLOv8n, 10 Epochs)",
        "model_name": "YOLOv8n",
        "relative_path": "artifacts/training/baseline-10ep/weights/best.pt",
        "training_epochs": 10,
        "image_size": 640,
        "precision": 0.8344,
        "recall": 0.6765,
        "map50": 0.7941,
        "map50_95": 0.5490,
        "metrics_type": "Baseline Evaluation (10 Epochs)",
        "is_default": True,
        "notes": "Verified production default baseline checkpoint.",
    },
    "experiment_b": {
        "key": "experiment_b",
        "label": "Experiment B (YOLOv8n, 17/30 Epochs)",
        "model_name": "YOLOv8n (Experiment B)",
        "relative_path": "artifacts/training/experiments/experiment-B-30ep/weights/best.pt",
        "training_epochs": 17,
        "image_size": 640,
        "precision": 0.8595,
        "recall": 0.6979,
        "map50": 0.8191,
        "map50_95": 0.5543,
        "metrics_type": "Experiment B Validation (Stopped at Epoch 17/30)",
        "is_default": False,
        "notes": "Underwater augmentation + cos_lr run stopped early at epoch 17; inspect threshold calibration before promotion.",
    },
    "grouped_yolov8n": {
        "key": "grouped_yolov8n",
        "label": "Grouped-Split YOLOv8n (10 Epochs, Zero-Leakage)",
        "model_name": "YOLOv8n (Video-Grouped Split)",
        "relative_path": "artifacts/training/experiments/grouped-split-yolov8n/weights/best.pt",
        "training_epochs": 10,
        "image_size": 640,
        "precision": 0.5772,
        "recall": 0.5642,
        "map50": 0.4681,
        "map50_95": 0.2768,
        "metrics_type": "Video-Grouped Validation (10 Epochs, 0 Shared Videos)",
        "is_default": False,
        "notes": "Fresh YOLOv8n trained on zero-leakage video-grouped TrashCan split (1,402 train / 351 val images, 0 shared video IDs).",
    },
}

MODEL_ALIASES: Dict[str, str] = {
    "baseline": "baseline",
    "baseline-10ep": "baseline",
    "default": "baseline",
    "experiment_b": "experiment_b",
    "experiment-b": "experiment_b",
    "experiment-b-30ep": "experiment_b",
    "exp_b": "experiment_b",
    "grouped_yolov8n": "grouped_yolov8n",
    "grouped-yolov8n": "grouped_yolov8n",
    "grouped-split-yolov8n": "grouped_yolov8n",
    "grouped": "grouped_yolov8n",
}


def normalize_model_key(model_spec: Optional[str]) -> Optional[str]:
    """Maps a model name or alias to a canonical MODEL_REGISTRY key if known."""
    if not model_spec:
        return None
    cleaned = model_spec.strip().lower().replace(" ", "_")
    return MODEL_ALIASES.get(cleaned)


def validate_threshold(value: Any, name: str = "threshold", default: float = 0.25) -> float:
    """Parses and validates a confidence or IoU threshold in (0.0, 1.0]."""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if 0.0 < parsed <= 1.0:
        return parsed
    raise ValueError(f"{name} must be in the range (0.0, 1.0], got {parsed}")


def get_active_model_spec() -> str:
    """Returns the configured model path override or registry key (defaults to 'baseline')."""
    custom_path = os.getenv("AQUAGUARD_MODEL_PATH", "").strip()
    if custom_path:
        return custom_path
    model_key = os.getenv("AQUAGUARD_MODEL", DEFAULT_MODEL_KEY).strip()
    return model_key or DEFAULT_MODEL_KEY


def validate_checkpoint_file(checkpoint_path: Path, verify_load: bool = False) -> Path:
    """Validates checkpoint existence, non-empty size, and optional torch/YOLO readability."""
    if not checkpoint_path.exists() or not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint file not found: {checkpoint_path}")
    if checkpoint_path.stat().st_size == 0:
        raise ValueError(f"Model checkpoint file is empty: {checkpoint_path}")
    if verify_load:
        try:
            import torch
            ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
            if not isinstance(ckpt, dict) or ("model" not in ckpt and "ema" not in ckpt):
                raise ValueError(f"Checkpoint file does not contain expected YOLO weights: {checkpoint_path}")
        except Exception as exc:
            raise RuntimeError(f"Failed to load model checkpoint {checkpoint_path}: {exc}") from exc
    return checkpoint_path


def resolve_model_checkpoint(
    model_spec: Optional[str] = None,
    verify_load: bool = False,
) -> tuple[Path, Dict[str, Any]]:
    """
    Resolves a checkpoint key ('baseline', 'experiment_b') or relative/absolute path
    to a validated Path plus metadata without using hardcoded user paths.
    """
    spec = (model_spec or get_active_model_spec()).strip()
    canonical_key = normalize_model_key(spec)

    if canonical_key and canonical_key in MODEL_REGISTRY:
        meta = dict(MODEL_REGISTRY[canonical_key])
        candidate = (BASE_DIR / meta["relative_path"]).resolve()
        validate_checkpoint_file(candidate, verify_load=verify_load)
        meta["resolved_path"] = str(candidate).replace("\\", "/")
        return candidate, meta

    candidate = Path(spec)
    if not candidate.is_absolute():
        candidate = BASE_DIR / candidate
    candidate = candidate.resolve()
    validate_checkpoint_file(candidate, verify_load=verify_load)

    # Check if custom path points directly to one of the registered checkpoints
    for key, entry in MODEL_REGISTRY.items():
        registered_path = (BASE_DIR / entry["relative_path"]).resolve()
        if candidate == registered_path:
            meta = dict(entry)
            meta["resolved_path"] = str(candidate).replace("\\", "/")
            return candidate, meta

    custom_meta = {
        "key": "custom",
        "label": f"Custom Checkpoint ({candidate.name})",
        "model_name": "YOLOv8n (Custom)",
        "relative_path": str(candidate).replace("\\", "/"),
        "training_epochs": None,
        "image_size": 640,
        "precision": None,
        "recall": None,
        "map50": None,
        "map50_95": None,
        "metrics_type": "Custom Checkpoint",
        "is_default": False,
        "notes": "Custom checkpoint path configured via AQUAGUARD_MODEL_PATH or argument.",
        "resolved_path": str(candidate).replace("\\", "/"),
    }
    return candidate, custom_meta


def list_available_models() -> Dict[str, Dict[str, Any]]:
    """Lists registered checkpoints along with local availability status."""
    catalog: Dict[str, Dict[str, Any]] = {}
    for key, entry in MODEL_REGISTRY.items():
        path = (BASE_DIR / entry["relative_path"]).resolve()
        item = dict(entry)
        item["available"] = path.exists() and path.is_file() and path.stat().st_size > 0
        item["resolved_path"] = str(path).replace("\\", "/")
        catalog[key] = item
    return catalog


def get_runtime_config() -> Dict[str, Any]:
    """Returns active environment-driven runtime settings across pipelines and API."""
    raw_conf = os.getenv("DEFAULT_CONFIDENCE_THRESHOLD", "0.25").strip()
    try:
        default_confidence = validate_threshold(raw_conf, "DEFAULT_CONFIDENCE_THRESHOLD", default=0.25)
    except ValueError:
        default_confidence = 0.25

    raw_iou = os.getenv("DEFAULT_IOU_THRESHOLD", "0.45").strip()
    try:
        default_iou = validate_threshold(raw_iou, "DEFAULT_IOU_THRESHOLD", default=0.45)
    except ValueError:
        default_iou = 0.45

    raw_port = os.getenv("API_PORT", os.getenv("PORT", "8000")).strip()
    try:
        api_port = int(raw_port)
    except ValueError:
        api_port = 8000

    api_host = os.getenv("API_HOST", os.getenv("HOST", "0.0.0.0")).strip() or "0.0.0.0"
    device = os.getenv("DEVICE", "cpu").strip() or "cpu"
    api_env = (os.getenv("API_ENV", "development").strip() or "development").lower()
    raw_debug = os.getenv("AQUAGUARD_DEBUG", "false").strip().lower()
    debug_enabled = raw_debug in {"1", "true", "yes"} and api_env != "production"

    raw_cors = os.getenv("API_CORS_ORIGINS", "").strip()
    cors_origins: List[str] = ["http://127.0.0.1:8000", "http://localhost:8000"]
    if raw_cors:
        try:
            parsed_cors = json.loads(raw_cors)
            if isinstance(parsed_cors, list) and all(isinstance(x, str) for x in parsed_cors):
                cors_origins = [x.strip() for x in parsed_cors if x.strip()]
        except json.JSONDecodeError:
            cors_origins = [x.strip() for x in raw_cors.split(",") if x.strip()]

    def _int_env(name: str, default: int, lo: int, hi: int) -> int:
        raw = os.getenv(name, "").strip()
        if not raw:
            return default
        try:
            val = int(raw)
            return max(lo, min(hi, val))
        except ValueError:
            return default

    max_image_mb = _int_env("MAX_IMAGE_UPLOAD_MB", 15, 1, 100)
    max_video_mb = _int_env("MAX_VIDEO_UPLOAD_MB", 100, 1, 500)
    max_conc_inference = _int_env("MAX_CONCURRENT_INFERENCE", 4, 1, 16)
    max_conc_video = _int_env("MAX_CONCURRENT_VIDEO_JOBS", 2, 1, 8)
    upload_retention_s = _int_env("UPLOAD_RETENTION_SECONDS", 3600, 0, 86400)

    active_spec = get_active_model_spec()
    try:
        resolved_path, active_meta = resolve_model_checkpoint(active_spec)
        active_model_key = active_meta["key"]
        active_model_path = str(resolved_path).replace("\\", "/")
    except Exception:
        active_model_key = normalize_model_key(active_spec) or DEFAULT_MODEL_KEY
        active_model_path = str((BASE_DIR / MODEL_REGISTRY[DEFAULT_MODEL_KEY]["relative_path"]).resolve()).replace("\\", "/")

    return {
        "base_dir": str(BASE_DIR),
        "yolo_config_dir": str(resolve_yolo_config_dir()),
        "device": device,
        "default_confidence_threshold": default_confidence,
        "default_iou_threshold": default_iou,
        "active_model": active_model_key,
        "active_model_path": active_model_path,
        "api_host": api_host,
        "api_port": api_port,
        "api_env": api_env,
        "debug": debug_enabled,
        "cors_origins": cors_origins,
        "max_image_upload_mb": max_image_mb,
        "max_image_upload_bytes": max_image_mb * 1024 * 1024,
        "max_video_upload_mb": max_video_mb,
        "max_video_upload_bytes": max_video_mb * 1024 * 1024,
        "max_concurrent_inference": max_conc_inference,
        "max_concurrent_video_jobs": max_conc_video,
        "upload_retention_seconds": upload_retention_s,
        "dataset_root": os.getenv("AQUAGUARD_DATASET_ROOT", ""),
    }


def configure_environment(
    env_path: Optional[Union[str, Path]] = None,
    override: bool = False,
) -> Dict[str, Any]:
    """Loads `.env`, ensures project-local `YOLO_CONFIG_DIR` exists, and returns config."""
    load_project_env(env_path=env_path, override=override)
    ensure_yolo_config_dir()
    return get_runtime_config()


# Initialize environment immediately when ml_pipeline.config is imported
configure_environment()

# Legacy module-level constants preserved for backwards compatibility
AQUAGUARD_DATASET_ROOT = os.getenv("AQUAGUARD_DATASET_ROOT", "")
REPORT_JSON_PATH = os.getenv(
    "REPORT_JSON_PATH",
    str(BASE_DIR / "artifacts" / "dataset_report.json"),
)
REPORT_MD_PATH = os.getenv(
    "REPORT_MD_PATH",
    str(BASE_DIR / "artifacts" / "dataset_report.md"),
)


def get_dataset_config() -> dict:
    """Returns the current dataset configuration.

    Default dataset_root is retrieved from the AQUAGUARD_DATASET_ROOT env variable.
    """
    return {
        "dataset_root": os.getenv("AQUAGUARD_DATASET_ROOT", AQUAGUARD_DATASET_ROOT),
        "report_json_path": os.getenv("REPORT_JSON_PATH", REPORT_JSON_PATH),
        "report_md_path": os.getenv("REPORT_MD_PATH", REPORT_MD_PATH),
    }
