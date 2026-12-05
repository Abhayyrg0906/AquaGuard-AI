"""Unit tests for ml_pipeline.features (Module 2)."""

import numpy as np
import pytest

from ml_pipeline.features import extract_region_features


def test_extract_region_features_empty_roi():
    features = extract_region_features(np.zeros((0, 0, 3), dtype=np.uint8))
    assert features["bbox_width"] == 0.0
    assert features["bbox_height"] == 0.0
    assert features["mask_area"] == 0


def test_extract_region_features_none_roi():
    features = extract_region_features(None)  # type: ignore
    assert features["bbox_width"] == 0.0
    assert features["aspect_ratio"] == 0.0


def test_extract_region_features_synthetic_circle():
    # Create a synthetic 100x100 BGR image with a white circle in the middle
    roi = np.zeros((100, 100, 3), dtype=np.uint8)
    roi[:, :] = (200, 100, 50)  # BGR background

    mask = np.zeros((100, 100), dtype=np.uint8)
    import cv2
    cv2.circle(mask, (50, 50), 30, 255, -1)

    features = extract_region_features(
        roi_bgr=roi,
        mask=mask,
        bbox=(10.0, 20.0, 110.0, 120.0),
        img_shape=(640, 640)
    )

    assert features["bbox_width"] == 100.0
    assert features["bbox_height"] == 100.0
    assert features["aspect_ratio"] == 1.0
    assert features["mask_area"] > 2500  # pi * 30^2 ~= 2827
    assert features["contour_area"] > 2500
    assert features["contour_perimeter"] > 150
    assert 0.7 <= features["compactness"] <= 1.0  # circle has high compactness
    assert features["extent"] > 0.2
    assert features["solidity"] > 0.9  # circle is convex, solidity close to 1.0

    # Color checks: mean RGB should correspond to BGR (200, 100, 50) -> RGB (50, 100, 200)
    assert abs(features["mean_color_rgb"][0] - 50.0) < 1.0
    assert abs(features["mean_color_rgb"][1] - 100.0) < 1.0
    assert abs(features["mean_color_rgb"][2] - 200.0) < 1.0
    assert len(features["mean_color_hsv"]) == 3


def test_extract_region_features_without_mask():
    # When mask is None, default foreground is entire ROI
    roi = np.full((50, 100, 3), 128, dtype=np.uint8)
    features = extract_region_features(roi_bgr=roi)

    assert features["bbox_width"] == 100.0
    assert features["bbox_height"] == 50.0
    assert features["aspect_ratio"] == 2.0
    assert features["mask_area"] == 5000
    assert features["extent"] == 1.0 or features["extent"] > 0.9


def test_extract_region_features_mismatched_mask_size():
    roi = np.zeros((40, 40, 3), dtype=np.uint8)
    mask = np.ones((20, 20), dtype=np.uint8) * 255
    features = extract_region_features(roi_bgr=roi, mask=mask)
    assert features["bbox_width"] == 40.0
    assert features["bbox_height"] == 40.0
    assert features["mask_area"] > 0
