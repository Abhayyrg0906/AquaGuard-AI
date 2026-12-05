"""Phase 5 end-to-end dashboard and FastAPI deployment readiness tests.

Covers dashboard HTML/JS assets, sample preview route, Baseline & Experiment B
image and video workflows, invalid/corrupted file handling with temp upload cleanup,
and zero-detection behavior.
"""

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import PREDICTIONS_DIR, app

client = TestClient(app)


def test_dashboard_phase5_elements_and_static_assets():
    res = client.get("/")
    assert res.status_code == 200
    html = res.text
    for expected in (
        'id="image-model-select"',
        'id="video-model-select"',
        'value="baseline"',
        'value="experiment_b"',
        'data-tab="history-tab"',
        'id="history-table-body"',
        'id="image-source-preview-box"',
        'id="image-input-error"',
        'id="video-input-error"',
        'role="tablist"',
    ):
        assert expected in html

    js_res = client.get("/static/js/app.js")
    assert js_res.status_code == 200
    assert "aquaguard_prediction_history_v1" in js_res.text
    assert "/api/v1/model-info?model_key=" in js_res.text

    css_res = client.get("/static/css/style.css")
    assert css_res.status_code == 200
    assert ".model-select" in css_res.text


def test_sample_preview_endpoint():
    res = client.get("/api/v1/samples/sample_image_unseen/preview")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("image/")

    missing = client.get("/api/v1/samples/does_not_exist/preview")
    assert missing.status_code == 404


def test_e2e_baseline_and_experiment_b_image_prediction():
    # 1. Baseline image prediction
    res_base = client.post(
        "/api/v1/predict/image",
        data={
            "sample_id": "sample_image_unseen",
            "model_key": "baseline",
            "confidence": "0.25",
            "iou": "0.45",
            "enable_segmentation": "true",
        },
    )
    assert res_base.status_code == 200
    b_data = res_base.json()
    assert b_data["status"] == "success"
    assert b_data["model_key"] == "baseline"
    assert b_data["detection_count"] >= 1
    assert b_data["detections"][0]["class_name"] == "plastic"
    assert b_data["detections"][0]["size_category"] in {"small", "medium", "large"}
    media_base = client.get(b_data["annotated_image_url"])
    assert media_base.status_code == 200

    # 2. Experiment B image prediction
    res_expb = client.post(
        "/api/v1/predict/image",
        data={
            "sample_id": "sample_image_unseen",
            "model_key": "experiment_b",
            "confidence": "0.45",
            "iou": "0.45",
            "enable_segmentation": "true",
        },
    )
    assert res_expb.status_code == 200
    e_data = res_expb.json()
    assert e_data["status"] == "success"
    assert e_data["model_key"] == "experiment_b"
    assert e_data["detection_count"] >= 1
    media_expb = client.get(e_data["annotated_image_url"])
    assert media_expb.status_code == 200


def test_e2e_baseline_and_experiment_b_video_prediction():
    for model_key, conf in [("baseline", "0.25"), ("experiment_b", "0.45")]:
        res = client.post(
            "/api/v1/predict/video",
            data={
                "sample_id": "sample_video_1",
                "model_key": model_key,
                "confidence": conf,
                "iou": "0.45",
            },
        )
        assert res.status_code == 200
        v_data = res.json()
        assert v_data["status"] == "success"
        assert v_data["model_key"] == model_key
        assert v_data["frames_processed"] == 30
        assert v_data["total_detections"] >= 1
        assert v_data["processing_fps"] > 0
        assert v_data["source"] == "synthetic_test.mp4"
        vid_media = client.get(v_data["output_video_url"])
        assert vid_media.status_code == 200


def test_e2e_no_detection_handling_image_and_video():
    img_res = client.post(
        "/api/v1/predict/image",
        data={
            "sample_id": "sample_image_unseen",
            "model_key": "baseline",
            "confidence": "0.99",
            "iou": "0.45",
        },
    )
    assert img_res.status_code == 200
    img_data = img_res.json()
    assert img_data["detection_count"] == 0
    assert "No floating plastic waste detected" in img_data["message"]

    vid_res = client.post(
        "/api/v1/predict/video",
        data={
            "sample_id": "sample_video_1",
            "model_key": "baseline",
            "confidence": "0.99",
            "iou": "0.45",
        },
    )
    assert vid_res.status_code == 200
    vid_data = vid_res.json()
    assert vid_data["frames_processed"] == 30
    assert vid_data["total_detections"] == 0


def test_e2e_invalid_file_handling_and_temp_cleanup():
    before_uploads = set(PREDICTIONS_DIR.glob("upload_*"))

    # Bad extension
    bad_ext = client.post(
        "/api/v1/predict/image",
        files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert bad_ext.status_code == 400

    # Valid extension but corrupt image payload
    corrupt_img = client.post(
        "/api/v1/predict/image",
        files={"file": ("corrupt.jpg", io.BytesIO(b"not-a-valid-jpeg"), "image/jpeg")},
    )
    assert corrupt_img.status_code == 400

    # Bad video extension
    bad_vid_ext = client.post(
        "/api/v1/predict/video",
        files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert bad_vid_ext.status_code == 400

    # Valid extension but corrupt video payload
    corrupt_vid = client.post(
        "/api/v1/predict/video",
        files={"file": ("corrupt.mp4", io.BytesIO(b"not-a-valid-mp4"), "video/mp4")},
    )
    assert corrupt_vid.status_code == 400

    after_uploads = set(PREDICTIONS_DIR.glob("upload_*"))
    assert after_uploads == before_uploads
