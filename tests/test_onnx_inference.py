"""Automated tests for Phase 2 ONNX export and ONNX Runtime inference."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from ml_pipeline.export_onnx import export_to_onnx
from ml_pipeline.onnx_inference import (
    ONNXPlasticDetector,
    _letterbox_bgr,
    _nms_boxes_xyxy,
    _parse_names_metadata,
)


@pytest.fixture
def dummy_onnx_file(tmp_path):
    p = tmp_path / "dummy.onnx"
    p.write_bytes(b"mock-onnx-bytes")
    return p


@pytest.fixture
def sample_bgr_image(tmp_path):
    img_path = tmp_path / "sample.jpg"
    img = Image.new("RGB", (480, 270), color=(30, 100, 180))
    img.save(img_path)
    return img_path


def test_missing_onnx_model_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        ONNXPlasticDetector("nonexistent_model_xyz.onnx")


def test_export_to_onnx_missing_source_raises():
    with pytest.raises(FileNotFoundError):
        export_to_onnx("nonexistent_weights.pt", "out/best.onnx")


def test_parse_names_metadata():
    assert _parse_names_metadata("{0: 'plastic'}") == {0: "plastic"}
    assert _parse_names_metadata("['plastic', 'other']") == {0: "plastic", 1: "other"}
    assert _parse_names_metadata(None) == {0: "plastic"}
    assert _parse_names_metadata("malformed{{{") == {0: "plastic"}


def test_letterbox_bgr_preserves_target_shape():
    img = np.zeros((270, 480, 3), dtype=np.uint8)
    padded, ratio, pad = _letterbox_bgr(img, new_shape=(640, 640))
    assert padded.shape == (640, 640, 3)
    assert ratio == pytest.approx(640 / 480, rel=1e-4)
    assert pad[0] == 0
    assert pad[1] > 0


def test_nms_boxes_xyxy_suppresses_overlaps():
    boxes = np.array(
        [
            [10.0, 10.0, 50.0, 50.0],
            [12.0, 12.0, 51.0, 51.0],
            [200.0, 200.0, 250.0, 250.0],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.75, 0.85], dtype=np.float32)
    kept = _nms_boxes_xyxy(boxes, scores, iou_threshold=0.45)
    assert kept == [0, 2]


@patch("ml_pipeline.onnx_inference.ort.InferenceSession")
def test_onnx_detector_initialization_and_metadata(mock_session_cls, dummy_onnx_file):
    mock_session = MagicMock()
    mock_input = MagicMock()
    mock_input.name = "images"
    mock_input.shape = [1, 3, 640, 640]
    mock_output = MagicMock()
    mock_output.name = "output0"
    mock_meta = MagicMock()
    mock_meta.custom_metadata_map = {"names": "{0: 'plastic'}"}

    mock_session.get_inputs.return_value = [mock_input]
    mock_session.get_outputs.return_value = [mock_output]
    mock_session.get_modelmeta.return_value = mock_meta
    mock_session_cls.return_value = mock_session

    detector = ONNXPlasticDetector(dummy_onnx_file, confidence=0.3, iou=0.5)
    assert detector.input_name == "images"
    assert detector.output_name == "output0"
    assert detector.input_width == 640
    assert detector.input_height == 640
    assert detector.names == {0: "plastic"}


@patch("ml_pipeline.onnx_inference.ort.InferenceSession")
def test_onnx_detector_invalid_image_handling(mock_session_cls, dummy_onnx_file, tmp_path):
    mock_session = MagicMock()
    mock_input = MagicMock()
    mock_input.name = "images"
    mock_input.shape = [1, 3, 640, 640]
    mock_output = MagicMock()
    mock_output.name = "output0"
    mock_meta = MagicMock()
    mock_meta.custom_metadata_map = {"names": "{0: 'plastic'}"}
    mock_session.get_inputs.return_value = [mock_input]
    mock_session.get_outputs.return_value = [mock_output]
    mock_session.get_modelmeta.return_value = mock_meta
    mock_session_cls.return_value = mock_session

    detector = ONNXPlasticDetector(dummy_onnx_file)

    with pytest.raises(FileNotFoundError):
        detector.predict(tmp_path / "missing.jpg")

    corrupt_img = tmp_path / "corrupt.jpg"
    corrupt_img.write_bytes(b"not-a-valid-jpeg")
    with pytest.raises(ValueError):
        detector.predict(corrupt_img)

    with pytest.raises(ValueError):
        detector.predict(np.array([]))

    with pytest.raises(ValueError):
        detector.predict(12345)  # type: ignore[arg-type]


@patch("ml_pipeline.onnx_inference.ort.InferenceSession")
def test_onnx_detector_output_format_compatibility(mock_session_cls, dummy_onnx_file, sample_bgr_image, tmp_path):
    mock_session = MagicMock()
    mock_input = MagicMock()
    mock_input.name = "images"
    mock_input.shape = [1, 3, 640, 640]
    mock_output = MagicMock()
    mock_output.name = "output0"
    mock_meta = MagicMock()
    mock_meta.custom_metadata_map = {"names": "{0: 'plastic'}"}
    mock_session.get_inputs.return_value = [mock_input]
    mock_session.get_outputs.return_value = [mock_output]
    mock_session.get_modelmeta.return_value = mock_meta

    # Mock YOLOv8 raw output tensor: (1, 5, 8400) -> anchor 0 at center of 640x640 with high confidence
    raw_out = np.zeros((1, 5, 8400), dtype=np.float32)
    raw_out[0, 0, 0] = 320.0  # cx
    raw_out[0, 1, 0] = 320.0  # cy
    raw_out[0, 2, 0] = 160.0  # w
    raw_out[0, 3, 0] = 120.0  # h
    raw_out[0, 4, 0] = 0.88   # class 0 confidence
    mock_session.run.return_value = [raw_out]
    mock_session_cls.return_value = mock_session

    detector = ONNXPlasticDetector(dummy_onnx_file, confidence=0.25, iou=0.45)
    res = detector.predict(sample_bgr_image)

    # Verify exact schema compatibility with PlasticDetector
    for key in ("source", "image_width", "image_height", "detection_count", "detections", "inference_time_ms"):
        assert key in res

    assert res["image_width"] == 480
    assert res["image_height"] == 270
    assert res["detection_count"] == 1
    det = res["detections"][0]
    for det_key in ("class_id", "class_name", "confidence", "x1", "y1", "x2", "y2", "bbox_area", "relative_area", "size_category"):
        assert det_key in det
    assert det["class_id"] == 0
    assert det["class_name"] == "plastic"
    assert det["confidence"] == pytest.approx(0.88, abs=1e-3)
    assert det["size_category"] in {"small", "medium", "large"}

    # Verify annotate() produces an image file cleanly
    out_img = tmp_path / "annotated_onnx.jpg"
    ann_res = detector.annotate(sample_bgr_image, out_img)
    assert out_img.exists()
    assert ann_res["detection_count"] == 1


def test_real_onnx_and_pytorch_prediction_consistency():
    """Verifies real exported ONNX model loads and aligns with PyTorch predictions if artifacts exist."""
    pt_path = Path("artifacts/training/baseline-10ep/weights/best.pt")
    onnx_path = Path("artifacts/training/onnx/best.onnx")
    sample_img = Path("artifacts/sample_data/new_test.jpg")

    if not (pt_path.exists() and onnx_path.exists() and sample_img.exists()):
        pytest.skip("Trained baseline/ONNX artifacts not present in workspace.")

    from ml_pipeline.inference import PlasticDetector

    pt_det = PlasticDetector(pt_path, confidence=0.25, iou=0.45, device="cpu")
    onnx_det = ONNXPlasticDetector(onnx_path, confidence=0.25, iou=0.45)

    r_pt = pt_det.predict(sample_img)
    r_ox = onnx_det.predict(sample_img)

    assert r_pt["detection_count"] == r_ox["detection_count"] == 1
    assert r_ox["detections"][0]["class_name"] == "plastic"
    assert abs(r_pt["detections"][0]["confidence"] - r_ox["detections"][0]["confidence"]) < 0.05
