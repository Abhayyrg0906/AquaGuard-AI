"""Phase 1 (Retraining Cycle) unit and integration tests for AquaGuard AI.

Covers video-grouped dataset integrity, grouped_yolov8n checkpoint loading and
registry integration (preserving baseline as default), real image/video
inference compatibility, and FastAPI endpoint selection.
"""

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from fastapi.testclient import TestClient

from app.main import app
from ml_pipeline.config import (
    BASE_DIR,
    DEFAULT_MODEL_KEY,
    list_available_models,
    resolve_model_checkpoint,
)
from ml_pipeline.inference import PlasticDetector
from ml_pipeline.prepare_grouped_split import inspect_split_leakage
from ml_pipeline.video_inference import process_video

client = TestClient(app)


def test_grouped_dataset_integrity_and_zero_leakage():
    grouped_dir = BASE_DIR / "artifacts" / "yolo_dataset_video_grouped"
    dataset_yaml = grouped_dir / "dataset.yaml"
    assert dataset_yaml.exists()

    cfg = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    assert cfg["names"] == {0: "plastic"}

    leakage = inspect_split_leakage(grouped_dir)
    assert leakage["train_images"] == 1402
    assert leakage["val_images"] == 351
    assert leakage["train_boxes"] == 1490
    assert leakage["val_boxes"] == 374
    assert leakage["train_unique_videos"] == 81
    assert leakage["val_unique_videos"] == 16
    assert leakage["shared_video_ids_count"] == 0
    assert leakage["shared_md5_hashes_count"] == 0
    assert leakage["has_video_leakage"] is False


def test_grouped_checkpoint_registered_and_baseline_remains_default(monkeypatch):
    monkeypatch.delenv("AQUAGUARD_MODEL", raising=False)
    monkeypatch.delenv("AQUAGUARD_MODEL_PATH", raising=False)

    default_path, default_meta = resolve_model_checkpoint()
    assert DEFAULT_MODEL_KEY == "baseline"
    assert default_meta["key"] == "baseline"
    assert default_meta["is_default"] is True
    assert default_path.exists()

    catalog = list_available_models()
    assert "grouped_yolov8n" in catalog
    assert catalog["grouped_yolov8n"]["available"] is True
    assert catalog["grouped_yolov8n"]["is_default"] is False

    for alias in ("grouped_yolov8n", "grouped-split-yolov8n", "grouped"):
        path, meta = resolve_model_checkpoint(alias, verify_load=True)
        assert meta["key"] == "grouped_yolov8n"
        assert "grouped-split-yolov8n" in str(path).replace("\\", "/")
        assert path.exists() and path.stat().st_size > 0


def test_api_model_info_exposes_grouped_model_without_changing_default():
    default_resp = client.get("/api/v1/model-info")
    assert default_resp.status_code == 200
    default_data = default_resp.json()
    assert default_data["active_model_key"] == "baseline"

    keys = {m["key"]: m for m in default_data["available_models"]}
    assert "baseline" in keys and keys["baseline"]["is_default"] is True
    assert "experiment_b" in keys and keys["experiment_b"]["is_default"] is False
    assert "grouped_yolov8n" in keys and keys["grouped_yolov8n"]["is_default"] is False

    grouped_resp = client.get("/api/v1/model-info?model_key=grouped_yolov8n")
    assert grouped_resp.status_code == 200
    g_data = grouped_resp.json()
    assert g_data["active_model_key"] == "grouped_yolov8n"
    assert g_data["training_epochs"] == 10
    assert g_data["precision"] == pytest.approx(0.5772, abs=1e-4)
    assert g_data["recall"] == pytest.approx(0.5642, abs=1e-4)
    assert g_data["map50"] == pytest.approx(0.4681, abs=1e-4)
    assert g_data["map50_95"] == pytest.approx(0.2768, abs=1e-4)


def test_grouped_image_inference_and_api_endpoint():
    sample_img = BASE_DIR / "artifacts" / "sample_data" / "new_test.jpg"
    if not sample_img.exists():
        pytest.skip("Sample image new_test.jpg not present")

    detector = PlasticDetector("grouped_yolov8n", confidence=0.25, iou=0.45, device="cpu")
    res = detector.predict(sample_img)
    assert res["detection_count"] >= 1
    assert all(d["class_name"] == "plastic" for d in res["detections"])

    with open(sample_img, "rb") as f:
        resp = client.post(
            "/api/v1/predict/image",
            files={"file": ("new_test.jpg", f, "image/jpeg")},
            data={
                "model_key": "grouped_yolov8n",
                "confidence": "0.25",
                "iou": "0.45",
                "enable_segmentation": "false",
            },
        )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["model_key"] == "grouped_yolov8n"
    assert "grouped-split-yolov8n" in payload["model_path"]
    assert payload["detection_count"] >= 1


def test_grouped_video_inference_and_api_endpoint(tmp_path):
    sample_vid = BASE_DIR / "artifacts" / "sample_data" / "synthetic_test.mp4"
    if not sample_vid.exists():
        pytest.skip("Sample video synthetic_test.mp4 not present")

    out_vid = tmp_path / "grouped_video_out.mp4"
    result = process_video(
        model_path="grouped_yolov8n",
        source_path=str(sample_vid),
        output_path=str(out_vid),
        confidence=0.25,
        iou=0.45,
        device="cpu",
    )
    assert result["frames_processed"] == 30
    assert out_vid.exists() and out_vid.stat().st_size > 0

    vid_buf = io.BytesIO(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
    with patch("app.main.process_video") as mock_pv:
        mock_pv.return_value = {
            "frames_processed": 30,
            "total_detections": 24,
            "average_inference_time_ms": 50.0,
            "average_processing_time_ms": 55.0,
            "total_processing_time_s": 1.65,
            "processing_fps": 18.18,
            "video_codec": "avc1",
        }
        resp = client.post(
            "/api/v1/predict/video",
            files={"file": ("clip.mp4", vid_buf, "video/mp4")},
            data={"model_key": "grouped_yolov8n", "confidence": "0.25", "iou": "0.45"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["model_key"] == "grouped_yolov8n"
        assert "grouped-split-yolov8n" in mock_pv.call_args.kwargs["model_path"]
