"""AquaGuard AI - Module 3: Plastic Waste Detection and Classification.

Production-grade inference engine wrapper for AquaGuard AI waste detection.
Loads trained YOLOv8 models, performs single-class ("plastic") object detection,
computes geometric size categories, and provides optional post-detection segmentation.
"""

import sys
import os
import time
import json
import logging
import argparse
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Union, List, Dict, Any, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ml_pipeline.config import configure_environment, ensure_yolo_config_dir

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Configure .env and writable YOLO_CONFIG_DIR before importing ultralytics
configure_environment()

# Import YOLO safely
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

_YOLO_MODEL_CACHE: "OrderedDict[str, Tuple[Any, threading.RLock]]" = OrderedDict()
_YOLO_CACHE_LOCK = threading.Lock()
_KEY_LOAD_LOCKS: Dict[str, threading.Lock] = {}
_MAX_CACHED_MODELS = 3


def get_model_cache_stats() -> Dict[str, Any]:
    """Returns diagnostics for the bounded in-process YOLO model cache."""
    with _YOLO_CACHE_LOCK:
        return {"cached_models": len(_YOLO_MODEL_CACHE), "max_cached_models": _MAX_CACHED_MODELS}


def clear_model_cache() -> None:
    """Clears cached YOLO model instances from process memory."""
    with _YOLO_CACHE_LOCK:
        _YOLO_MODEL_CACHE.clear()


def _get_model_entry(resolved_path: Path) -> Tuple[Any, threading.RLock]:
    """Loads/retrieves `(yolo_instance, predict_lock)` with bounded LRU reuse and per-key load deduplication."""
    is_mock = hasattr(YOLO, "_mock_self") or "mock" in type(YOLO).__name__.lower()
    if is_mock:
        return YOLO(resolved_path), threading.RLock()

    cache_key = str(resolved_path.resolve())
    with _YOLO_CACHE_LOCK:
        if cache_key in _YOLO_MODEL_CACHE:
            _YOLO_MODEL_CACHE.move_to_end(cache_key)
            return _YOLO_MODEL_CACHE[cache_key]
        key_lock = _KEY_LOAD_LOCKS.setdefault(cache_key, threading.Lock())

    # Deduplicate concurrent cold loads per checkpoint without blocking other checkpoints
    with key_lock:
        with _YOLO_CACHE_LOCK:
            if cache_key in _YOLO_MODEL_CACHE:
                _YOLO_MODEL_CACHE.move_to_end(cache_key)
                return _YOLO_MODEL_CACHE[cache_key]

        logger.info(f"Loading YOLO model weights from: {resolved_path}")
        instance = YOLO(resolved_path)
        entry = (instance, threading.RLock())

        with _YOLO_CACHE_LOCK:
            _YOLO_MODEL_CACHE[cache_key] = entry
            _YOLO_MODEL_CACHE.move_to_end(cache_key)
            while len(_YOLO_MODEL_CACHE) > _MAX_CACHED_MODELS:
                _YOLO_MODEL_CACHE.popitem(last=False)
        return entry


def _load_cached_yolo(resolved_path: Path) -> Any:
    """Backward-compatible helper returning the cached YOLO model instance."""
    instance, _ = _get_model_entry(resolved_path)
    return instance


def compute_size_category(relative_area: float) -> str:
    """
    Computes geometric object size category based on relative image area.

    IMPORTANT NOTE:
    The size category is a geometric post-processing descriptor and not a
    machine-learning classification label.

    Categories:
        - small:  relative_area < 0.01 (< 1% of total image area)
        - medium: 0.01 <= relative_area <= 0.05 (1% to 5% of total image area)
        - large:  relative_area > 0.05 (> 5% of total image area)
    """
    if relative_area < 0.01:
        return "small"
    elif relative_area <= 0.05:
        return "medium"
    else:
        return "large"


class PlasticDetector:
    """
    Production-grade inference engine wrapper for AquaGuard AI waste detection.
    Loads trained YOLO models and outputs structured dictionaries.
    """
    def __init__(self, model_path: Optional[Union[str, Path]] = None, confidence: float = 0.25, iou: float = 0.45, device: str = ""):
        from ml_pipeline.config import normalize_model_key, resolve_model_checkpoint, validate_threshold

        if model_path is None or normalize_model_key(str(model_path)) is not None:
            resolved_path, meta = resolve_model_checkpoint(str(model_path) if model_path is not None else None)
            self.model_path = resolved_path
            self.model_key = meta.get("key", "custom")
        else:
            self.model_path = Path(model_path)
            self.model_key = "custom"

        # Validate model checkpoint existence
        if not self.model_path.exists() or not self.model_path.is_file():
            raise FileNotFoundError(f"YOLO model weights file not found at: {self.model_path}")
        if self.model_path.stat().st_size == 0:
            raise ValueError(f"YOLO model weights file is empty: {self.model_path}")

        self.confidence = validate_threshold(confidence, "confidence", default=0.25)
        self.iou = validate_threshold(iou, "iou", default=0.45)
        self.device = device

        if YOLO is None:
            raise ImportError("Ultralytics package is missing. Run 'pip install ultralytics'")

        ensure_yolo_config_dir()
        self.model, self._predict_lock = _get_model_entry(self.model_path)

    def predict(self, source: Union[str, Path, np.ndarray]) -> Dict[str, Any]:
        """
        Performs inference on the image source (file path or numpy array)
        and returns a structured prediction dictionary.
        """
        source_name = "numpy_array"
        img_width = 0
        img_height = 0
        
        # 1. Input type and path validation
        if isinstance(source, (str, Path)):
            img_path = Path(source)
            if not img_path.exists() or not img_path.is_file():
                raise FileNotFoundError(f"Input image path does not exist: {img_path}")
            source_name = str(img_path)
            
            try:
                with Image.open(img_path) as img:
                    img_width, img_height = img.size
            except Exception as e:
                raise ValueError(f"Failed to read image at {img_path}: {e}")
                
        elif isinstance(source, np.ndarray):
            if source.size == 0 or len(source.shape) < 2:
                raise ValueError("Input numpy array is empty or has invalid shape.")
            # numpy shape is (H, W, C) or (H, W)
            img_height, img_width = source.shape[:2]
        else:
            raise ValueError("Input source must be an image file path or a numpy array.")
            
        # 2. Run model prediction with latency measuring
        start_time = time.perf_counter()
        
        predict_kwargs = {
            "conf": self.confidence,
            "iou": self.iou,
            "verbose": False
        }
        if self.device:
            predict_kwargs["device"] = self.device
            
        predict_lock = getattr(self, "_predict_lock", None)
        if predict_lock is not None:
            with predict_lock:
                results = self.model.predict(
                    source,
                    **predict_kwargs
                )
        else:
            results = self.model.predict(
                source,
                **predict_kwargs
            )
        
        end_time = time.perf_counter()
        inference_time_ms = (end_time - start_time) * 1000.0
        
        # 3. Extract and structure results
        detections = []
        result = results[0]
        total_img_area = float(img_width * img_height) if (img_width > 0 and img_height > 0) else 1.0
        
        if result.boxes is not None:
            for box in result.boxes:
                # Extract coordinates
                xyxy = box.xyxy[0].tolist() if hasattr(box.xyxy[0], "tolist") else list(box.xyxy[0])
                conf = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = self.model.names.get(class_id, f"class_{class_id}")
                
                x1 = float(round(xyxy[0], 2))
                y1 = float(round(xyxy[1], 2))
                x2 = float(round(xyxy[2], 2))
                y2 = float(round(xyxy[3], 2))
                
                bbox_w = max(0.0, x2 - x1)
                bbox_h = max(0.0, y2 - y1)
                bbox_area = float(round(bbox_w * bbox_h, 2))
                relative_area = float(round(bbox_area / total_img_area, 6))
                size_category = compute_size_category(relative_area)
                
                detections.append({
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": float(round(conf, 4)),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "bbox_area": bbox_area,
                    "relative_area": relative_area,
                    "size_category": size_category
                })
                
        return {
            "source": source_name,
            "image_width": img_width,
            "image_height": img_height,
            "detection_count": len(detections),
            "detections": detections,
            "inference_time_ms": float(round(inference_time_ms, 2))
        }

    def annotate(self, source: Union[str, Path, np.ndarray], output_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Runs prediction, draws colored boxes and class labels, saves the image,
        and returns the structured detection result dictionary.
        """
        # Run prediction
        pred_res = self.predict(source)
        
        # Open source image for drawing
        if isinstance(source, (str, Path)):
            img = Image.open(source).convert("RGB")
        elif isinstance(source, np.ndarray):
            img = Image.fromarray(source).convert("RGB")
        else:
            raise ValueError("Input source must be an image file path or a numpy array.")
            
        draw = ImageDraw.Draw(img)
        
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None
            
        # Draw each bounding box
        for det in pred_res["detections"]:
            x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
            
            # Draw bounding box
            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
            
            # Format text label (including size descriptor if available)
            size_tag = f" [{det.get('size_category', '')}]" if det.get('size_category') else ""
            label = f"{det['class_name']}{size_tag} {det['confidence']:.2f}"
            
            # Calculate text size for label background block
            try:
                if hasattr(draw, "textsize"):
                    text_w, text_h = draw.textsize(label, font=font)
                else:
                    bbox = draw.textbbox((0, 0), label, font=font)
                    text_w = bbox[2] - bbox[0]
                    text_h = bbox[3] - bbox[1]
            except Exception:
                text_w, text_h = len(label) * 6, 12
                
            # Draw label block above bounding box
            label_y = max(0, y1 - text_h - 4)
            draw.rectangle([x1, label_y, x1 + text_w + 4, y1], fill="red")
            draw.text((x1 + 2, label_y + 2), label, fill="white", font=font)
            
        # Save annotated image
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_p)
        logger.info(f"Annotated output image saved to: {out_p}")
        
        return pred_res


def run_multi_image_inference(detector: PlasticDetector, source_dir: Union[str, Path], output_dir: Union[str, Path], max_images: int = None) -> Dict[str, Any]:
    """
    Runs inference on a directory of images, saves annotated images to output/images/,
    and writes predictions.json containing summary statistics and image detections.
    """
    source_path = Path(source_dir)
    out_dir = Path(output_dir)
    
    if not source_path.exists() or not source_path.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source_path}")
        
    # Enumerate and sort supported images
    image_files = sorted([
        p for p in source_path.glob("*")
        if p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ])
    
    if max_images is not None:
        image_files = image_files[:max_images]
        
    logger.info(f"Found {len(image_files)} images to process in {source_path}")
    
    # Create directories
    out_dir.mkdir(parents=True, exist_ok=True)
    images_out_dir = out_dir / "images"
    images_out_dir.mkdir(parents=True, exist_ok=True)
    
    results = []
    total_images = len(image_files)
    images_with_detections = 0
    total_detections = 0
    sum_confidence = 0.0
    sum_inference_time = 0.0
    
    for p in image_files:
        out_image_path = images_out_dir / p.name
        # Run prediction and annotation
        pred_res = detector.annotate(p, out_image_path)
        
        det_count = pred_res["detection_count"]
        total_detections += det_count
        if det_count > 0:
            images_with_detections += 1
            for d in pred_res["detections"]:
                sum_confidence += d["confidence"]
                
        sum_inference_time += pred_res["inference_time_ms"]
        
        # Use relative/basename for source inside output JSON
        pred_res_copy = pred_res.copy()
        pred_res_copy["source"] = p.name
        results.append(pred_res_copy)
        
    avg_detections = total_detections / total_images if total_images > 0 else 0.0
    avg_confidence = sum_confidence / total_detections if total_detections > 0 else 0.0
    avg_inference_time = sum_inference_time / total_images if total_images > 0 else 0.0
    
    summary = {
        "images_processed": total_images,
        "images_with_detections": images_with_detections,
        "total_detections": total_detections,
        "average_detections_per_image": float(round(avg_detections, 4)),
        "average_confidence": float(round(avg_confidence, 4)),
        "average_inference_time_ms": float(round(avg_inference_time, 2))
    }
    
    output_data = {
        "summary": summary,
        "results": results
    }
    
    # Write predictions.json
    predictions_json_path = out_dir / "predictions.json"
    with open(predictions_json_path, "w") as f:
        json.dump(output_data, f, indent=4)
        
    logger.info(f"Multi-image inference prediction results saved to: {predictions_json_path}")
    return output_data


def main():
    parser = argparse.ArgumentParser(
        description="AquaGuard AI - single image inference engine runner"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained YOLO model weights (.pt)"
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to input image or directory of images"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save annotated output image (or directory for multi-image)"
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Confidence threshold"
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="Intersection-over-Union threshold"
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Maximum number of images to process when source is a directory"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Device override (e.g. cpu, cuda)"
    )
    
    args = parser.parse_args()
    
    try:
        source_path = Path(args.source)
        if not source_path.exists():
            raise FileNotFoundError(f"Source path does not exist: {source_path}")
            
        detector = PlasticDetector(
            model_path=args.model,
            confidence=args.confidence,
            iou=args.iou,
            device=args.device
        )
        
        if source_path.is_dir():
            if not args.output:
                raise ValueError("Output directory (--output) is required when source is a directory.")
            logger.info(f"Running multi-image inference on directory: {args.source}")
            result = run_multi_image_inference(
                detector=detector,
                source_dir=args.source,
                output_dir=args.output,
                max_images=args.max_images
            )
            print(json.dumps(result["summary"], indent=4))
        elif source_path.is_file():
            if args.output:
                out_path = Path(args.output)
                if out_path.exists() and out_path.is_dir():
                    raise ValueError(f"Output path must be a file path, not a directory: {out_path}")
                logger.info(f"Running prediction and annotation on: {args.source}")
                result = detector.annotate(args.source, args.output)
            else:
                logger.info(f"Running prediction on: {args.source}")
                result = detector.predict(args.source)
                
            print(json.dumps(result, indent=4))
        else:
            raise ValueError(f"Source path must be a file or directory: {source_path}")
            
    except Exception as e:
        logger.error(f"Inference run failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
