"""Phase 4 unit and integration tests for AquaGuard AI.

Covers configurable checkpoint selection, invalid/corrupted checkpoint validation,
threshold validation, API compatibility & config overrides, image/video inference
parity, and zero-leakage video-ID-grouped dataset splitting.
"""

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app, resolve_model_path
from ml_pipeline.config import (
    BASE_DIR,
    MODEL_REGISTRY,
    get_runtime_config,
    list_available_models,
    resolve_model_checkpoint,
    validate_threshold,
)
from ml_pipeline.inference import PlasticDetector
from ml_pipeline.prepare_grouped_split import create_video_grouped_split, extract_video_id, inspect_split_leakage
from ml_pipeline.video_inference import process_video

client = TestClient(app)


def test_default_model_checkpoint_is_baseline(monkeypatch):
    monkeypatch.delenv("AQUAGUARD_MODEL", raising=False)
    monkeypatch.delenv("AQUAGUARD_MODEL_PATH", raising=False)
    path, meta = resolve_model_checkpoint()
    assert meta["key"] == "baseline"
    assert path.exists()
    assert path.name == "best.pt"
    assert "baseline-10ep" in str(path).replace("\\", "/")


def test_select_experiment_b_via_env_and_alias(monkeypatch):
    monkeypatch.delenv("AQUAGUARD_MODEL_PATH", raising=False)
    monkeypatch.setenv("AQUAGUARD_MODEL", "experiment_b")
    path, meta = resolve_model_checkpoint()
    assert meta["key"] == "experiment_b"
    assert meta["training_epochs"] == 17
    assert "experiment-B-30ep" in str(path).replace("\\", "/")

    monkeypatch.setenv("AQUAGUARD_MODEL", "experiment-b")
    path_alias, meta_alias = resolve_model_checkpoint()
    assert path_alias == path
    assert meta_alias["key"] == "experiment_b"


def test_relative_custom_model_path_env(monkeypatch):
    monkeypatch.setenv("AQUAGUARD_MODEL_PATH", "artifacts/training/baseline-10ep/weights/best.pt")
    path, meta = resolve_model_checkpoint()
    assert path == (BASE_DIR / MODEL_REGISTRY["baseline"]["relative_path"]).resolve()
    assert meta["key"] == "baseline"


def test_invalid_or_corrupted_checkpoints(tmp_path):
    missing = tmp_path / "does_not_exist.pt"
    with pytest.raises(FileNotFoundError):
        resolve_model_checkpoint(str(missing))

    empty_file = tmp_path / "empty.pt"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError):
        resolve_model_checkpoint(str(empty_file))

    corrupt_file = tmp_path / "corrupt.pt"
    corrupt_file.write_bytes(b"not-a-valid-pytorch-checkpoint")
    with pytest.raises(RuntimeError):
        resolve_model_checkpoint(str(corrupt_file), verify_load=True)


def test_verify_load_registered_checkpoints():
    for key in ("baseline", "experiment_b"):
        path, meta = resolve_model_checkpoint(key, verify_load=True)
        assert path.exists()
        assert meta["key"] == key


def test_threshold_validation_and_runtime_config(monkeypatch):
    assert validate_threshold("0.40", "conf") == pytest.approx(0.40)
    assert validate_threshold(1.0, "iou") == pytest.approx(1.0)
    with pytest.raises(ValueError):
        validate_threshold(0.0, "conf")
    with pytest.raises(ValueError):
        validate_threshold(-0.1, "conf")
    with pytest.raises(ValueError):
        validate_threshold(1.25, "iou")

    monkeypatch.setenv("AQUAGUARD_MODEL", "experiment_b")
    monkeypatch.setenv("DEFAULT_CONFIDENCE_THRESHOLD", "0.40")
    monkeypatch.setenv("DEFAULT_IOU_THRESHOLD", "0.50")
    cfg = get_runtime_config()
    assert cfg["active_model"] == "experiment_b"
    assert cfg["default_confidence_threshold"] == pytest.approx(0.40)
    assert cfg["default_iou_threshold"] == pytest.approx(0.50)


def test_list_available_models_contains_both():
    catalog = list_available_models()
    assert "baseline" in catalog
    assert "experiment_b" in catalog
    assert catalog["baseline"]["is_default"] is True
    assert catalog["experiment_b"]["is_default"] is False
    assert catalog["baseline"]["available"] is True
    assert catalog["experiment_b"]["available"] is True


def test_api_health_and_model_info_default_baseline(monkeypatch):
    monkeypatch.delenv("AQUAGUARD_MODEL", raising=False)
    monkeypatch.delenv("AQUAGUARD_MODEL_PATH", raising=False)
    monkeypatch.delenv("DEFAULT_CONFIDENCE_THRESHOLD", raising=False)
    monkeypatch.delenv("DEFAULT_IOU_THRESHOLD", raising=False)

    h = client.get("/api/v1/health")
    assert h.status_code == 200
    hd = h.json()
    assert hd["status"] == "healthy"
    assert hd["active_model_key"] == "baseline"
    assert hd["default_confidence"] == pytest.approx(0.25)
    assert hd["default_iou"] == pytest.approx(0.45)

    m = client.get("/api/v1/model-info")
    assert m.status_code == 200
    md = m.json()
    assert md["active_model_key"] == "baseline"
    assert md["precision"] == pytest.approx(0.8344)
    assert md["recall"] == pytest.approx(0.6765)
    assert md["map50"] == pytest.approx(0.7941)
    assert md["map50_95"] == pytest.approx(0.5490)
    assert {item["key"] for item in md["available_models"]} >= {"baseline", "experiment_b"}


def test_api_model_info_experiment_b(monkeypatch):
    res = client.get("/api/v1/model-info?model_key=experiment_b")
    assert res.status_code == 200
    data = res.json()
    assert data["active_model_key"] == "experiment_b"
    assert data["training_epochs"] == 17
    assert data["precision"] == pytest.approx(0.8595)
    assert data["recall"] == pytest.approx(0.6979)

    monkeypatch.setenv("AQUAGUARD_MODEL", "experiment_b")
    res_env = client.get("/api/v1/model-info")
    assert res_env.status_code == 200
    assert res_env.json()["active_model_key"] == "experiment_b"

    bad = client.get("/api/v1/model-info?model_key=missing_checkpoint.pt")
    assert bad.status_code == 400


def test_api_predict_image_model_key_and_invalid_thresholds():
    img_buf = io.BytesIO(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9")

    bad_conf = client.post(
        "/api/v1/predict/image",
        files={"file": ("test.jpg", img_buf, "image/jpeg")},
        data={"confidence": "1.5"},
    )
    assert bad_conf.status_code == 400

    img_buf.seek(0)
    bad_model = client.post(
        "/api/v1/predict/image",
        files={"file": ("test.jpg", img_buf, "image/jpeg")},
        data={"model_key": "unknown_nonexistent_model.pt"},
    )
    assert bad_model.status_code == 400

    img_buf.seek(0)
    with patch("app.main.PlasticDetector") as mock_det_cls:
        mock_det = MagicMock()
        mock_det.annotate.return_value = {
            "image_width": 640,
            "image_height": 480,
            "detection_count": 0,
            "detections": [],
            "inference_time_ms": 25.0,
        }
        mock_det_cls.return_value = mock_det

        resp = client.post(
            "/api/v1/predict/image",
            files={"file": ("test.jpg", img_buf, "image/jpeg")},
            data={"model_key": "experiment_b", "confidence": "0.40", "iou": "0.45", "enable_segmentation": "false"},
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["model_key"] == "experiment_b"
        assert payload["confidence_threshold"] == pytest.approx(0.40)
        assert payload["iou_threshold"] == pytest.approx(0.45)
        called_kwargs = mock_det_cls.call_args.kwargs
        assert "experiment-B-30ep" in str(called_kwargs["model_path"])
        assert called_kwargs["confidence"] == pytest.approx(0.40)
        assert called_kwargs["iou"] == pytest.approx(0.45)


def test_api_predict_video_model_key_and_threshold_validation():
    vid_buf = io.BytesIO(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")

    bad_iou = client.post(
        "/api/v1/predict/video",
        files={"file": ("clip.mp4", vid_buf, "video/mp4")},
        data={"iou": "0.0"},
    )
    assert bad_iou.status_code == 400

    vid_buf.seek(0)
    with patch("app.main.process_video") as mock_pv:
        mock_pv.return_value = {
            "frames_processed": 10,
            "total_detections": 2,
            "average_inference_time_ms": 50.0,
            "average_processing_time_ms": 55.0,
            "total_processing_time_s": 0.55,
            "processing_fps": 18.18,
        }
        resp = client.post(
            "/api/v1/predict/video",
            files={"file": ("clip.mp4", vid_buf, "video/mp4")},
            data={"model_key": "experiment_b", "confidence": "0.40", "iou": "0.45"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["model_key"] == "experiment_b"
        assert data["confidence_threshold"] == pytest.approx(0.40)
        assert "experiment-B-30ep" in mock_pv.call_args.kwargs["model_path"]


def test_image_inference_schema_parity_real_models():
    sample_img = BASE_DIR / "artifacts" / "sample_data" / "new_test.jpg"
    if not sample_img.exists():
        pytest.skip("Sample image new_test.jpg not present")

    det_base = PlasticDetector("baseline", confidence=0.25, iou=0.45, device="cpu")
    det_expb = PlasticDetector("experiment_b", confidence=0.25, iou=0.45, device="cpu")

    res_base = det_base.predict(sample_img)
    res_expb = det_expb.predict(sample_img)

    assert set(res_base.keys()) == set(res_expb.keys())
    assert res_base["image_width"] == res_expb["image_width"]
    assert res_base["image_height"] == res_expb["image_height"]


def test_video_inference_missing_source_raises():
    baseline_path, _ = resolve_model_checkpoint("baseline")
    with pytest.raises(FileNotFoundError):
        process_video(str(baseline_path), "nonexistent_source_12345.mp4", "unused_out.mp4")


def test_video_grouped_split_zero_leakage(tmp_path):
    src = tmp_path / "src_yolo"
    dst = tmp_path / "grouped_yolo"

    for split, names in [
        ("train", ["vid_000001_frame000001.jpg", "vid_000001_frame000002.jpg", "vid_000002_frame000001.jpg", "vid_000003_frame000001.jpg"]),
        ("val", ["vid_000001_frame000003.jpg", "vid_000004_frame000001.jpg", "vid_000005_frame000001.jpg"]),
    ]:
        (src / "images" / split).mkdir(parents=True, exist_ok=True)
        (src / "labels" / split).mkdir(parents=True, exist_ok=True)
        for idx, name in enumerate(names):
            # Unique dummy image bytes so md5 hashes are distinct per frame
            (src / "images" / split / name).write_bytes(f"img-{split}-{name}-{idx}".encode("utf-8"))
            (src / "labels" / split / f"{Path(name).stem}.txt").write_text("0 0.500000 0.500000 0.200000 0.200000\n", encoding="utf-8")

    src_leak = inspect_split_leakage(src)
    assert src_leak["has_video_leakage"] is True
    assert src_leak["shared_video_ids"] == ["vid_000001"]

    report = create_video_grouped_split(src, dst, val_ratio=0.25, seed=42)
    grp_audit = report["grouped_split"]["split_audit"]
    assert grp_audit["has_video_leakage"] is False
    assert grp_audit["shared_video_ids_count"] == 0
    assert grp_audit["train_images"] + grp_audit["val_images"] == 7
    assert grp_audit["train_boxes"] + grp_audit["val_boxes"] == 7
    assert report["grouped_split"]["all_splits_valid"] is True
    assert (dst / "dataset.yaml").exists()
    assert extract_video_id("vid_000143_frame0000015.jpg") == "vid_000143"
