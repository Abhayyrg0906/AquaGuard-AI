"""AquaGuard AI - Module 2: Feature Extraction.

Extracts geometric, shape, and color features from segmented plastic waste regions
and bounding-box regions of interest (ROI).
"""

import logging
from typing import Dict, Any, Tuple, Optional, List
import numpy as np

logger = logging.getLogger(__name__)


def extract_region_features(
    roi_bgr: np.ndarray,
    mask: Optional[np.ndarray] = None,
    bbox: Optional[Tuple[float, float, float, float]] = None,
    img_shape: Optional[Tuple[int, int]] = None
) -> Dict[str, Any]:
    """
    Extracts geometric, shape, and color features from an ROI and optional binary mask.

    Args:
        roi_bgr: Crop of the detected region in BGR format (H, W, 3).
        mask: Optional binary mask uint8 (0 or 255) of shape (H, W).
        bbox: Optional (x1, y1, x2, y2) bounding box coordinates in the original image.
        img_shape: Optional (height, width) of the original full image.

    Returns:
        Dictionary of extracted numerical features.
    """
    features: Dict[str, Any] = {
        "bbox_width": 0.0,
        "bbox_height": 0.0,
        "bbox_area": 0.0,
        "aspect_ratio": 0.0,
        "mask_area": 0,
        "contour_area": 0.0,
        "contour_perimeter": 0.0,
        "compactness": 0.0,
        "extent": 0.0,
        "solidity": 0.0,
        "mean_color_rgb": [0.0, 0.0, 0.0],
        "mean_color_hsv": [0.0, 0.0, 0.0]
    }

    if roi_bgr is None or not isinstance(roi_bgr, np.ndarray) or roi_bgr.size == 0:
        return features

    h, w = roi_bgr.shape[:2]
    features["bbox_width"] = float(w)
    features["bbox_height"] = float(h)
    features["bbox_area"] = float(w * h)
    features["aspect_ratio"] = float(round(w / h, 4)) if h > 0 else 0.0

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        features["bbox_width"] = float(round(bw, 2))
        features["bbox_height"] = float(round(bh, 2))
        features["bbox_area"] = float(round(bw * bh, 2))
        features["aspect_ratio"] = float(round(bw / bh, 4)) if bh > 0 else 0.0

    # If mask is not provided or empty, create a full foreground mask
    if mask is None or not isinstance(mask, np.ndarray) or mask.size == 0:
        mask = np.ones((h, w), dtype=np.uint8) * 255

    if mask.shape[:2] != (h, w):
        try:
            import cv2
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        except Exception:
            mask = np.ones((h, w), dtype=np.uint8) * 255

    # 1. Pixel area
    mask_pixels = int(np.count_nonzero(mask > 0))
    features["mask_area"] = mask_pixels

    # 2. Contour geometric and shape analysis
    try:
        import cv2
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            # Largest contour
            c = max(contours, key=cv2.contourArea)
            c_area = float(cv2.contourArea(c))
            c_perimeter = float(cv2.arcLength(c, True))
            features["contour_area"] = float(round(c_area, 2))
            features["contour_perimeter"] = float(round(c_perimeter, 2))

            # Compactness: 4 * pi * area / perimeter^2
            if c_perimeter > 0:
                compactness = (4.0 * np.pi * c_area) / (c_perimeter ** 2)
                features["compactness"] = float(round(min(1.0, compactness), 4))

            # Extent: contour area / bounding box area
            bbox_area = features["bbox_area"]
            if bbox_area > 0:
                features["extent"] = float(round(min(1.0, c_area / bbox_area), 4))

            # Solidity: contour area / convex hull area
            hull = cv2.convexHull(c)
            hull_area = float(cv2.contourArea(hull))
            if hull_area > 0:
                features["solidity"] = float(round(min(1.0, c_area / hull_area), 4))
        else:
            # Fallback if no contours found
            features["contour_area"] = float(mask_pixels)
            features["contour_perimeter"] = float(2 * (w + h))
    except Exception as e:
        logger.debug(f"OpenCV contour analysis skipped: {e}")
        features["contour_area"] = float(mask_pixels)
        features["contour_perimeter"] = float(2 * (w + h))

    # 3. Color Features (Mean RGB and HSV in masked region)
    try:
        import cv2
        # Ensure 3-channel BGR
        if len(roi_bgr.shape) == 2:
            roi_bgr = cv2.cvtColor(roi_bgr, cv2.COLOR_GRAY2BGR)

        roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

        mask_bool = (mask > 0)
        if np.any(mask_bool):
            mean_rgb = roi_rgb[mask_bool].mean(axis=0)
            mean_hsv = roi_hsv[mask_bool].mean(axis=0)
        else:
            mean_rgb = roi_rgb.mean(axis=(0, 1))
            mean_hsv = roi_hsv.mean(axis=(0, 1))

        features["mean_color_rgb"] = [float(round(v, 2)) for v in mean_rgb]
        features["mean_color_hsv"] = [float(round(v, 2)) for v in mean_hsv]

    except Exception as e:
        logger.debug(f"Color feature extraction fallback: {e}")
        if len(roi_bgr.shape) == 3:
            mean_bgr = roi_bgr.mean(axis=(0, 1))
            features["mean_color_rgb"] = [float(round(mean_bgr[2], 2)), float(round(mean_bgr[1], 2)), float(round(mean_bgr[0], 2))]

    return features
