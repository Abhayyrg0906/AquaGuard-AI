"""Phase 3 automated tests for AquaGuard AI Advanced Analytics & Exportable Reports.

Covers CSV generation & formula-injection escaping, sanitized JSON exports
(no filesystem path leaks), missing-tracking & empty-result fallbacks, invalid
session validation (HTTP 400/404), self-contained HTML report generation,
analytics aggregation bins, FastAPI export headers/filenames, and dashboard DOM
integrity.
"""

import csv
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import PREDICTIONS_DIR, app
from ml_pipeline.analytics_export import (
    SESSION_STORE,
    compute_video_analytics,
    generate_html_report,
    generate_session_json,
    generate_tracks_csv,
    sanitize_session_payload,
)

client = TestClient(app)


def _sample_session_dict() -> dict:
    return {
        "session_id": "phase3test01",
        "source": r"C:\secret_user_dir\river_clip.mp4",
        "model_key": "baseline",
        "model_label": "Original Baseline (YOLOv8n, 10 Epochs)",
        "confidence_threshold": 0.25,
        "iou_threshold": 0.45,
        "video_codec": "h264",
        "video_metadata": {"width": 480, "height": 270, "source_fps": 10.0, "duration_s": 1.0},
        "tracking_enabled": True,
        "tracker_name": "bytetrack",
        "frames_processed": 10,
        "total_frame_detections": 14,
        "total_unique_objects": 2,
        "active_tracks": 1,
        "peak_concurrent_tracks": 2,
        "average_track_duration_s": 0.70,
        "processing_fps": 12.5,
        "average_inference_time_ms": 75.0,
        "average_processing_time_ms": 80.0,
        "average_tracking_time_ms": 1.8,
        "total_processing_time_s": 0.80,
        "size_distribution": {"small": 10, "medium": 4, "large": 0},
        "unique_size_distribution": {"small": 1, "medium": 1, "large": 0},
        "track_statistics": [
            {
                "track_id": 1,
                "class_id": 0,
                "class_name": "plastic",
                "size_category": "small",
                "first_frame": 1,
                "last_frame": 10,
                "frames_observed": 10,
                "average_confidence": 0.82,
                "max_confidence": 0.90,
                "duration_s": 1.0,
            },
            {
                "track_id": 2,
                "class_id": 0,
                "class_name": "plastic",
                "size_category": "medium",
                "first_frame": 3,
                "last_frame": 6,
                "frames_observed": 4,
                "average_confidence": 0.44,
                "max_confidence": 0.51,
                "duration_s": 0.4,
            },
        ],
        "frame_timeline": [
            {"frame": f, "timestamp_s": round((f - 1) * 0.1, 2), "detections": 2 if 3 <= f <= 6 else 1, "active_tracks": 2 if 3 <= f <= 6 else 1}
            for f in range(1, 11)
        ],
    }


def _create_synthetic_video(dst_path: Path, num_frames: int = 5) -> None:
    writer = cv2.VideoWriter(str(dst_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (480, 270))
    assert writer.isOpened()
    for i in range(num_frames):
        frame = np.full((270, 480, 3), (85, 65, 30), dtype=np.uint8)
        cv2.rectangle(frame, (80 + i * 6, 90), (140 + i * 6, 130), (235, 240, 245), -1)
        writer.write(frame)
    writer.release()


def test_csv_generation_contents_and_formula_safety():
    session = _sample_session_dict()
    session["track_statistics"][0]["class_name"] = "=CMD()"
    csv_text = generate_tracks_csv(session)

    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 2
    assert rows[0]["track_id"] == "1"
    assert rows[0]["class_name"] == "'=CMD()"  # Formula injection guarded
    assert rows[0]["size_category"] == "small"
    assert rows[0]["first_frame"] == "1"
    assert rows[0]["last_frame"] == "10"
    assert rows[0]["frames_tracked"] == "10"
    assert rows[0]["detection_count"] == "10"
    assert float(rows[0]["average_confidence"]) == pytest.approx(0.82)
    assert float(rows[0]["track_duration_s"]) == pytest.approx(1.0)


def test_json_export_structure_and_no_server_path_leak():
    session = _sample_session_dict()
    exported = generate_session_json(session)
    dumped = json.dumps(exported)

    assert exported["source"] == "river_clip.mp4"
    assert "secret_user_dir" not in dumped
    assert "C:\\" not in dumped
    assert exported["model"]["model_key"] == "baseline"
    assert exported["tracker"]["tracker_name"] == "bytetrack"
    assert exported["summary"]["total_frames"] == 10
    assert exported["summary"]["total_frame_detections"] == 14
    assert exported["summary"]["total_unique_tracks"] == 2
    assert exported["summary"]["active_tracks"] == 1
    assert exported["summary"]["peak_concurrent_tracks"] == 2
    assert exported["summary"]["average_track_duration_s"] == pytest.approx(0.70)
    assert exported["performance"]["processing_fps"] == pytest.approx(12.5)
    assert exported["size_distribution"] == {"small": 10, "medium": 4, "large": 0}
    assert len(exported["track_statistics"]) == 2
    assert len(exported["limitations"]) >= 1


def test_analytics_aggregation_bins_and_timeline():
    clean = sanitize_session_payload(_sample_session_dict())
    analytics = compute_video_analytics(clean)

    assert analytics["has_timeline"] is True
    assert analytics["peak_detections_per_frame"] == 2
    assert analytics["frames_with_detections"] == 10

    dur_map = {b["label"]: b["count"] for b in analytics["duration_histogram"]}
    assert dur_map["<= 0.5s"] == 1  # track 2 (0.4s)
    assert dur_map["0.5–1.5s"] == 1  # track 1 (1.0s)

    conf_map = {b["label"]: b["count"] for b in analytics["confidence_histogram"]}
    assert conf_map["0.25–0.50"] == 1  # track 2 (0.44)
    assert conf_map["0.75–1.00"] == 1  # track 1 (0.82)


def test_empty_results_and_missing_tracking_data_graceful():
    empty_session = {
        "session_id": "empty0001",
        "source": "empty_water.mp4",
        "frames_processed": 15,
        "total_detections": 0,
        "tracking_enabled": False,
        "tracker_name": "none",
        "track_statistics": [],
        "frame_timeline": [],
    }
    csv_text = generate_tracks_csv(empty_session)
    lines = [ln for ln in csv_text.strip().splitlines() if ln]
    assert len(lines) == 1  # Header row only
    assert "track_id,class_name,size_category" in lines[0]

    json_payload = generate_session_json(empty_session)
    assert json_payload["tracker"]["tracking_enabled"] is False
    assert json_payload["summary"]["total_unique_tracks"] == 0
    assert json_payload["analytics"]["has_timeline"] is False

    report_html = generate_html_report(empty_session)
    assert "<!DOCTYPE html>" in report_html
    assert "empty_water.mp4" in report_html
    assert "Disabled (Detection Only)" in report_html
    assert "No tracked objects recorded" in report_html


def test_html_report_generation_includes_sections_and_escaping():
    session = _sample_session_dict()
    session["source"] = "<img onerror=alert(1)>_clip.mp4"
    html_text = generate_html_report(session)

    assert "<img onerror=alert(1)>" not in html_text
    assert "&lt;img onerror=alert(1)&gt;_clip.mp4" in html_text
    assert "480x270" in html_text
    assert "10.0 FPS" in html_text
    assert "Enabled (bytetrack)" in html_text
    assert "ID #1" in html_text
    assert "<svg" in html_text
    assert "Important Limitations" in html_text


def test_invalid_export_requests_return_400_and_404():
    missing_csv = client.get("/api/v1/video/sessions/nonexistent99/export/csv")
    assert missing_csv.status_code == 404

    missing_json = client.get("/api/v1/video/sessions/nonexistent99/export/json")
    assert missing_json.status_code == 404

    missing_report = client.get("/api/v1/video/sessions/nonexistent99/report")
    assert missing_report.status_code == 404

    bad_id = client.get("/api/v1/video/sessions/bad$id/export/csv")
    assert bad_id.status_code == 400


def test_e2e_video_prediction_and_export_endpoints(tmp_path):
    clip = tmp_path / "export_e2e_clip.mp4"
    _create_synthetic_video(clip, num_frames=5)

    with open(clip, "rb") as f:
        pred_resp = client.post(
            "/api/v1/predict/video",
            files={"file": ("export_e2e_clip.mp4", f, "video/mp4")},
            data={"model_key": "baseline", "confidence": "0.25", "iou": "0.45", "enable_tracking": "true"},
        )
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    sid = pred_data.get("session_id")
    assert sid and isinstance(sid, str)
    assert pred_data["video_metadata"]["width"] == 480
    assert pred_data["video_metadata"]["height"] == 270
    assert len(pred_data["frame_timeline"]) == 5
    assert pred_data["video_analytics"]["has_timeline"] is True

    # 1. Analytics endpoint
    an_res = client.get(f"/api/v1/video/sessions/{sid}/analytics")
    assert an_res.status_code == 200
    assert an_res.json()["session_id"] == sid

    # 2. CSV download headers & contents
    csv_res = client.get(f"/api/v1/video/sessions/{sid}/export/csv")
    assert csv_res.status_code == 200
    assert csv_res.headers["content-type"].startswith("text/csv")
    assert f'filename="aquaguard_tracks_{sid}.csv"' in csv_res.headers["content-disposition"]
    assert "track_id,class_name,size_category" in csv_res.text

    # 3. JSON download headers & no server path leak
    json_res = client.get(f"/api/v1/video/sessions/{sid}/export/json")
    assert json_res.status_code == 200
    assert json_res.headers["content-type"].startswith("application/json")
    assert f'filename="aquaguard_analytics_{sid}.json"' in json_res.headers["content-disposition"]
    parsed = json_res.json()
    assert parsed["summary"]["total_frames"] == 5
    assert "AquaGuard-AI" not in json_res.text

    # 4. HTML report download headers & contents
    rep_res = client.get(f"/api/v1/video/sessions/{sid}/report")
    assert rep_res.status_code == 200
    assert rep_res.headers["content-type"].startswith("text/html")
    assert f'filename="aquaguard_report_{sid}.html"' in rep_res.headers["content-disposition"]
    assert "AquaGuard AI — Video Analysis" in rep_res.text

    # Clean up generated output video file
    if pred_data.get("output_video_url"):
        (PREDICTIONS_DIR / Path(pred_data["output_video_url"]).name).unlink(missing_ok=True)
