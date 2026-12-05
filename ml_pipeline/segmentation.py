"""AquaGuard AI - Module 2: Plastic Waste Segmentation and Feature Extraction.

Implements post-detection region of interest (ROI) segmentation for detected plastic
objects using classical computer vision methods (Otsu thresholding, adaptive thresholding,
color filtering, and morphological operations), and coordinates feature extraction.

NOTE: This is a classical post-detection region segmentation pipeline, not an end-to-end
deep learning semantic segmentation model.
"""

import os
import uuid
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Union, List, Dict, Any, Tuple, Optional

import cv2
import numpy as np
from PIL import Image

from ml_pipeline.features import extract_region_features

logger = logging.getLogger(__name__)

# Default artifact storage for segmentation masks
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEGMENTATION_DIR = PROJECT_ROOT / "artifacts" / "segmentation"


@dataclass
class SegmentationConfig:
    """Configuration for classical post-detection ROI segmentation."""
    method: str = "otsu_morphology"  # "otsu_morphology", "adaptive_thresh", "color_contrast"
    blur_ksize: int = 5
    morph_kernel_size: int = 3
    morph_iterations: int = 1
    save_masks: bool = True
    output_dir: Optional[Union[str, Path]] = None


def segment_roi(
    roi_bgr: np.ndarray,
    config: Optional[SegmentationConfig] = None
) -> Tuple[bool, np.ndarray, Dict[str, Any]]:
    """
    Applies classical segmentation on a cropped plastic detection region.

    Args:
        roi_bgr: Crop of detected plastic object in BGR format.
        config: Segmentation configuration parameters.

    Returns:
        (success: bool, binary_mask: np.ndarray, info: Dict[str, Any])
    """
    if config is None:
        config = SegmentationConfig()

    info: Dict[str, Any] = {
        "method": config.method,
        "mask_area": 0,
        "contour_area": 0.0,
        "success": False,
        "error": None
    }

    if roi_bgr is None or not isinstance(roi_bgr, np.ndarray) or roi_bgr.size == 0:
        info["error"] = "ROI is empty or None."
        return False, np.zeros((1, 1), dtype=np.uint8), info

    h, w = roi_bgr.shape[:2]
    if h < 2 or w < 2:
        info["error"] = f"ROI too small for segmentation ({w}x{h})."
        return False, np.zeros((h, w), dtype=np.uint8), info

    try:
        # 1. Convert to grayscale and apply mild Gaussian blur
        if len(roi_bgr.shape) == 3:
            gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi_bgr.copy()

        k = max(3, config.blur_ksize | 1)  # ensure odd kernel size
        blurred = cv2.GaussianBlur(gray, (k, k), 0)

        # 2. Foreground segmentation based on method
        if config.method == "adaptive_thresh":
            # Adaptive thresholding for uneven aquatic illumination
            block_size = max(3, (min(h, w) // 2) | 1)
            block_size = max(3, min(block_size, 31))
            mask = cv2.adaptiveThreshold(
                blurred,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                block_size,
                2
            )
        elif config.method == "color_contrast":
            # HSV Saturation/Value enhancement for translucent/colored plastics
            if len(roi_bgr.shape) == 3:
                hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
                v_chan = hsv[:, :, 2]
                _, mask = cv2.threshold(v_chan, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            else:
                _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            # Default: Otsu thresholding + edge enhancement
            _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Determine foreground polarity using border pixels
        total_pixels = h * w
        border_mask = np.zeros((h, w), dtype=bool)
        border_mask[0, :] = True
        border_mask[-1, :] = True
        border_mask[:, 0] = True
        border_mask[:, -1] = True
        border_white_ratio = np.count_nonzero(mask[border_mask]) / max(1, np.count_nonzero(border_mask))

        # If the outer border is predominantly white (>75%) and inner isn't 100% white, invert
        white_ratio = np.count_nonzero(mask) / max(1, total_pixels)
        if border_white_ratio > 0.75 and white_ratio < 0.98:
            mask = cv2.bitwise_not(mask)

        # 3. Morphological cleanup (Opening removes noise, Closing seals holes)
        mk = max(1, config.morph_kernel_size)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=config.morph_iterations)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=config.morph_iterations)

        # 4. Filter noise contours, retain primary plastic region
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        refined_mask = np.zeros_like(mask)
        max_contour_area = 0.0

        if contours:
            min_area = 0.01 * total_pixels
            valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]
            if not valid_contours:
                valid_contours = [max(contours, key=cv2.contourArea)]

            cv2.drawContours(refined_mask, valid_contours, -1, 255, thickness=cv2.FILLED)
            max_contour_area = float(cv2.contourArea(max(valid_contours, key=cv2.contourArea)))
        else:
            refined_mask = cleaned

        # Fallback if morphological filtering eliminated all pixels
        if np.count_nonzero(refined_mask) == 0:
            refined_mask = mask if np.count_nonzero(mask) > 0 else np.ones((h, w), dtype=np.uint8) * 255
            max_contour_area = float(total_pixels)

        mask_area = int(np.count_nonzero(refined_mask))
        info["mask_area"] = mask_area
        info["contour_area"] = float(round(max_contour_area, 2))
        info["success"] = True

        return True, refined_mask, info

    except Exception as e:
        logger.exception("Error in segment_roi")
        info["error"] = str(e)
        return False, np.zeros((h, w), dtype=np.uint8), info


def segment_detections(
    image_source: Union[str, Path, np.ndarray, Image.Image],
    detections: List[Dict[str, Any]],
    config: Optional[SegmentationConfig] = None
) -> List[Dict[str, Any]]:
    """
    Performs post-detection region segmentation and feature extraction for each
    detected plastic object.

    Args:
        image_source: Original full image (file path, PIL image, or numpy array).
        detections: List of detection dictionaries (with x1, y1, x2, y2).
        config: Segmentation configuration options.

    Returns:
        List of structured segmentation and feature results corresponding to each detection.
    """
    if config is None:
        config = SegmentationConfig()

    out_dir = Path(config.output_dir) if config.output_dir else DEFAULT_SEGMENTATION_DIR
    if config.save_masks:
        out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load full image as BGR numpy array
    try:
        if isinstance(image_source, (str, Path)):
            img_bgr = cv2.imread(str(image_source))
            if img_bgr is None:
                raise ValueError(f"cv2.imread failed to load {image_source}")
        elif isinstance(image_source, Image.Image):
            rgb = np.array(image_source.convert("RGB"))
            img_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        elif isinstance(image_source, np.ndarray):
            if len(image_source.shape) == 2:
                img_bgr = cv2.cvtColor(image_source, cv2.COLOR_GRAY2BGR)
            elif image_source.shape[2] == 4:
                img_bgr = cv2.cvtColor(image_source, cv2.COLOR_BGRA2BGR)
            else:
                img_bgr = image_source.copy()
        else:
            raise ValueError(f"Unsupported image_source type: {type(image_source)}")
    except Exception as e:
        logger.error(f"Failed to load image for segmentation: {e}")
        # Return fallback items if image loading fails
        return [
            {
                "detection": d,
                "segmentation": {"success": False, "error": f"Image load failed: {str(e)}"},
                "features": {}
            }
            for d in detections
        ]

    img_h, img_w = img_bgr.shape[:2]
    results: List[Dict[str, Any]] = []

    for idx, det in enumerate(detections):
        try:
            # Extract coordinates from various possible formats
            raw_x1, raw_y1, raw_x2, raw_y2 = 0, 0, 0, 0
            if "box" in det and isinstance(det["box"], dict):
                raw_x1 = det["box"].get("x1", 0)
                raw_y1 = det["box"].get("y1", 0)
                raw_x2 = det["box"].get("x2", 0)
                raw_y2 = det["box"].get("y2", 0)
            elif "bbox" in det and isinstance(det["bbox"], (list, tuple)) and len(det["bbox"]) == 4:
                raw_x1, raw_y1, raw_x2, raw_y2 = det["bbox"]
            else:
                raw_x1 = det.get("x1", 0)
                raw_y1 = det.get("y1", 0)
                raw_x2 = det.get("x2", 0)
                raw_y2 = det.get("y2", 0)

            # Extract coordinates and clamp to image dimensions
            x1 = max(0, min(int(round(float(raw_x1))), img_w - 1))
            y1 = max(0, min(int(round(float(raw_y1))), img_h - 1))
            x2 = max(0, min(int(round(float(raw_x2))), img_w))
            y2 = max(0, min(int(round(float(raw_y2))), img_h))

            # Validate ROI dimensions
            if (x2 - x1) < 2 or (y2 - y1) < 2:
                results.append({
                    "detection": det,
                    "segmentation": {
                        "success": False,
                        "mask_area": 0,
                        "contour_area": 0.0,
                        "mask_path": None,
                        "method": config.method,
                        "message": "Detection bounding box ROI has 0 or negligible area."
                    },
                    "features": extract_region_features(np.zeros((1, 1, 3), dtype=np.uint8), bbox=(x1, y1, x2, y2))
                })
                continue

            roi = img_bgr[y1:y2, x1:x2]
            success, mask, info = segment_roi(roi, config)

            # Extract full features
            features = extract_region_features(
                roi_bgr=roi,
                mask=mask,
                bbox=(float(x1), float(y1), float(x2), float(y2)),
                img_shape=(img_h, img_w)
            )

            mask_rel_path: Optional[str] = None
            if success and config.save_masks:
                mask_filename = f"mask_{uuid.uuid4().hex[:8]}_det{idx}.png"
                mask_path = out_dir / mask_filename
                cv2.imwrite(str(mask_path), mask)
                # Store relative path for web and logging
                mask_rel_path = f"/media/segmentation/{mask_filename}" if "web" in str(out_dir) else str(mask_path).replace("\\", "/")

            info["mask_path"] = mask_rel_path
            info["message"] = (
                f"Successfully segmented {info['mask_area']} px foreground mask via {config.method}."
                if success
                else info.get("error", "Segmentation failed.")
            )

            results.append({
                "detection": det,
                "segmentation": info,
                "features": features
            })

        except Exception as e:
            logger.exception(f"Error segmenting detection #{idx}")
            results.append({
                "detection": det,
                "segmentation": {
                    "success": False,
                    "error": str(e),
                    "mask_path": None,
                    "method": config.method
                },
                "features": {}
            })

    return results
