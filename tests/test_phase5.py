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


def test_analytics_summary_endpoint_and_ui_theme_assets():
    import re

    res = client.get("/api/v1/analytics-summary")
    assert res.status_code == 200
    payload = res.json()

    rect = payload["phase3_comparison"]["validation_rect_true"]
    assert rect["baseline_10ep"]["precision"] == pytest.approx(0.8344)
    assert rect["experiment_B_30ep"]["precision"] == pytest.approx(0.8595)

    calib = payload["phase4_calibration"]
    assert [pt["confidence"] for pt in calib["baseline"]] == [0.25, 0.35, 0.4, 0.45, 0.49]
    assert [pt["confidence"] for pt in calib["experiment_b"]] == [0.25, 0.35, 0.4, 0.45, 0.49]
    assert payload["onnx_benchmark"]["image_benchmark"]["pytorch"]["fps"] == pytest.approx(10.59)
    assert payload["split_provenance"]["grouped_split"]["shared_video_ids_count"] == 0

    charts_js = client.get("/static/js/charts.js")
    assert charts_js.status_code == 200
    assert "renderModelComparisonChart" in charts_js.text

    html = client.get("/").text
    assert 'id="theme-toggle-btn"' in html
    assert "aquaguard_theme" in html
    assert 'id="chart-model-comparison"' in html
    assert 'id="chart-threshold-calibration"' in html
    assert 'id="chart-runtime-benchmark"' in html

    js_text = Path("app/static/js/app.js").read_text(encoding="utf-8") + charts_js.text
    dom_ids = sorted(set(re.findall(r"getElementById\('([^']+)'\)", js_text)))
    missing = [dom_id for dom_id in dom_ids if f'id="{dom_id}"' not in html]
    assert missing == []


def test_browser_compatible_h264_faststart_and_range_streaming():
    from ml_pipeline.video_inference import inspect_video_file

    html = client.get("/").text
    assert 'id="annotated-video-player"' in html
    assert 'id="stat-video-duration"' in html
    assert "autoplay" not in html.lower()

    js = Path("app/static/js/app.js").read_text(encoding="utf-8")
    for evt in ("loadedmetadata", "loadeddata", "canplay", "error"):
        assert evt in js

    prev_url = None
    for model_key, conf in [("baseline", "0.25"), ("experiment_b", "0.45")]:
        res = client.post(
            "/api/v1/predict/video",
            data={"sample_id": "sample_video_1", "model_key": model_key, "confidence": conf, "iou": "0.45"},
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["video_codec"] == "h264"
        media_url = payload["output_video_url"]
        assert media_url != prev_url
        prev_url = media_url

        out_file = PREDICTIONS_DIR / media_url.split("/")[-1]
        info = inspect_video_file(out_file)
        assert info["exists"] is True
        assert info["size_bytes"] > 0
        assert info["has_avc1"] is True
        assert info["has_mp4v"] is False
        assert info["faststart"] is True
        assert info["decodable"] is True
        assert info["frames"] == 30

        r_full = client.get(media_url)
        assert r_full.status_code == 200
        assert r_full.headers["content-type"] == "video/mp4"
        assert r_full.headers.get("accept-ranges") == "bytes"

        r_range = client.get(media_url, headers={"Range": "bytes=0-1023"})
        assert r_range.status_code == 206
        assert r_range.headers.get("content-range", "").startswith("bytes 0-1023/")


