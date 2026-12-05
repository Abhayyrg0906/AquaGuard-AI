"""Unit tests for ml_pipeline.segmentation (Module 2)."""

import tempfile
from pathlib import Path
import numpy as np
import cv2
import pytest
from PIL import Image

from ml_pipeline.segmentation import (
    SegmentationConfig,
    segment_roi,
    segment_detections
)


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


def test_segment_roi_empty():
    empty_roi = np.zeros((0, 0, 3), dtype=np.uint8)
    success, mask, info = segment_roi(empty_roi)
    assert success is False
    assert "empty" in info["error"].lower()


def test_segment_roi_too_small():
    tiny_roi = np.zeros((1, 1, 3), dtype=np.uint8)
    success, mask, info = segment_roi(tiny_roi)
    assert success is False
    assert "small" in info["error"].lower()


def test_segment_roi_otsu_morphology():
    # Synthetic image: dark water background, bright plastic bottle center
    roi = np.full((60, 60, 3), 30, dtype=np.uint8)
    cv2.circle(roi, (30, 30), 15, (220, 220, 220), -1)

    config = SegmentationConfig(method="otsu_morphology")
    success, mask, info = segment_roi(roi, config)

    assert success is True
    assert mask.shape == (60, 60)
    assert info["mask_area"] > 0
    assert info["contour_area"] > 0


def test_segment_roi_adaptive_thresh():
    roi = np.full((80, 80, 3), 50, dtype=np.uint8)
    cv2.rectangle(roi, (20, 20), (60, 60), (200, 200, 200), -1)

    config = SegmentationConfig(method="adaptive_thresh")
    success, mask, info = segment_roi(roi, config)

    assert success is True
    assert mask.shape == (80, 80)
    assert info["mask_area"] > 0


def test_segment_roi_color_contrast():
    # High saturation colored plastic
    roi = np.zeros((60, 60, 3), dtype=np.uint8)
    roi[:, :] = (120, 80, 40)  # low saturation background
    roi[20:40, 20:40] = (0, 0, 255)  # bright red plastic

    config = SegmentationConfig(method="color_contrast")
    success, mask, info = segment_roi(roi, config)

    assert success is True
    assert mask.shape == (60, 60)


def test_segment_detections_batch(temp_dir):
    # Create a 200x200 canvas with two mock plastics
    canvas = np.full((200, 200, 3), 40, dtype=np.uint8)
    # Object 1
    cv2.rectangle(canvas, (20, 20), (60, 80), (220, 220, 220), -1)
    # Object 2
    cv2.circle(canvas, (140, 140), 20, (200, 180, 50), -1)

    detections = [
        {
            "class_id": 0,
            "class_name": "plastic",
            "confidence": 0.92,
            "box": {"x1": 20, "y1": 20, "x2": 60, "y2": 80}
        },
        {
            "class_id": 0,
            "class_name": "plastic",
            "confidence": 0.85,
            "box": {"x1": 120, "y1": 120, "x2": 160, "y2": 160}
        }
    ]

    config = SegmentationConfig(save_masks=True, output_dir=temp_dir)
    results = segment_detections(canvas, detections, config=config)

    assert len(results) == 2
    assert results[0]["segmentation"]["success"] is True
    assert results[0]["features"]["mask_area"] > 0
    assert results[0]["features"]["compactness"] > 0
    assert results[1]["segmentation"]["success"] is True
    assert results[1]["features"]["aspect_ratio"] == 1.0


def test_segment_detections_with_invalid_box():
    canvas = np.zeros((100, 100, 3), dtype=np.uint8)
    detections = [
        {
            "class_id": 0,
            "class_name": "plastic",
            "confidence": 0.8,
            "box": {"x1": 50, "y1": 50, "x2": 50, "y2": 50}  # 0-area box
        }
    ]
    results = segment_detections(canvas, detections)
    assert len(results) == 1
    assert results[0]["segmentation"]["success"] is False
