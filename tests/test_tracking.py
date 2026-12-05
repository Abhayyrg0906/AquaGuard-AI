"""Phase 2 automated tests for AquaGuard AI Video Object Tracking (ByteTrack).

Covers YAML configuration loading, Kalman/IoU persistence across moving
frames, occlusion recovery and expiration, multi-object separation, empty-frame
handling, per-track lifecycle statistics, session isolation across uploads,
all 3 registered models, H.264 faststart video compatibility, API backward
compatibility, and invalid/corrupt upload cleanup.
"""

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import PREDICTIONS_DIR, app
from ml_pipeline.config import BASE_DIR, resolve_model_checkpoint
from ml_pipeline.tracker import (
    DEFAULT_TRACKER_CONFIG_PATH,
    PlasticByteTracker,
    TrackerConfig,
    load_tracker_config,
)
from ml_pipeline.video_inference import inspect_video_file, process_video

client = TestClient(app)


def _create_synthetic_moving_video(dst_path: Path, num_frames: int = 12, fps: float = 10.0) -> None:
    """Writes a deterministic synthetic video containing floating shapes for E2E checks."""
    w, h = 480, 270
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dst_path), fourcc, fps, (w, h))
    assert writer.isOpened(), "Could not create synthetic test input video"
    for i in range(num_frames):
        frame = np.full((h, w, 3), (85, 65, 30), dtype=np.uint8)
        # White floating bottle-like rectangle translating right
        x1 = 60 + i * 10
        cv2.rectangle(frame, (x1, 90), (x1 + 55, 130), (235, 240, 245), -1)
        # Second smaller object on lower-right frames 3..10
        if 2 <= i <= 9:
            cv2.rectangle(frame, (300 - i * 4, 180), (330 - i * 4, 205), (210, 225, 235), -1)
        writer.write(frame)
    writer.release()


# 1. Tracker configuration loading
def test_load_tracker_config_defaults_and_validation(tmp_path):
    cfg = load_tracker_config(DEFAULT_TRACKER_CONFIG_PATH)
    assert cfg.tracker_type == "bytetrack"
    assert cfg.track_high_thresh == pytest.approx(0.25)
    assert cfg.track_low_thresh == pytest.approx(0.10)
    assert cfg.new_track_thresh == pytest.approx(0.25)
    assert cfg.track_buffer == 30
    assert cfg.fuse_score is True

    missing = tmp_path / "missing_tracker.yaml"
    with pytest.raises(FileNotFoundError):
        load_tracker_config(missing)

    bad_yaml = tmp_path / "bad_tracker.yaml"
    bad_yaml.write_text("tracker_type: invalid_algo\ntrack_buffer: 30\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_tracker_config(bad_yaml)

    bad_thresh = tmp_path / "bad_thresh.yaml"
    bad_thresh.write_text("tracker_type: bytetrack\ntrack_high_thresh: 0.2\ntrack_low_thresh: 0.5\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_tracker_config(bad_thresh)


# 2 & 3. Persistent tracking and stable ID for continuously visible moving object
def test_persistent_single_object_stable_id_and_occlusion_recovery():
    cfg = TrackerConfig(track_buffer=4)
    tracker = PlasticByteTracker(config=cfg, frame_width=640, frame_height=480)

    seen_ids = []
    # Frames 1..5: visible moving right smoothly
    for f in range(1, 6):
        x = 100 + (f - 1) * 8
        out = tracker.update(
            [{"class_id": 0, "class_name": "plastic", "confidence": 0.85, "x1": x, "y1": 100, "x2": x + 60, "y2": 150}],
            frame_number=f,
            fps=10.0,
        )
        assert len(out) == 1
        seen_ids.append(out[0]["track_id"])

    # Frame 6: brief 1-frame disappearance (no detections)
    assert tracker.update([], frame_number=6, fps=10.0) == []

    # Frame 7: reappears near predicted position -> must keep SAME ID
    out_reappear = tracker.update(
        [{"class_id": 0, "class_name": "plastic", "confidence": 0.88, "x1": 148, "y1": 100, "x2": 208, "y2": 150}],
        frame_number=7,
        fps=10.0,
    )
    assert len(out_reappear) == 1
    seen_ids.append(out_reappear[0]["track_id"])
    assert set(seen_ids) == {1}

    # Frames 8..13: absent for 6 frames (> track_buffer=4), so expired and next sighting gets a new ID
    for f in range(8, 14):
        tracker.update([], frame_number=f, fps=10.0)
    out_new = tracker.update(
        [{"class_id": 0, "class_name": "plastic", "confidence": 0.80, "x1": 148, "y1": 100, "x2": 208, "y2": 150}],
        frame_number=14,
        fps=10.0,
    )
    assert out_new[0]["track_id"] == 2


# 4, 5, 6, 7. Multi-object tracking, empty frames, statistics, and unique counting
def test_multiple_objects_empty_frames_and_statistics():
    tracker = PlasticByteTracker(frame_width=480, frame_height=270)

    # Frame 1: no detections
    assert tracker.update([], frame_number=1, fps=10.0) == []

    # Frame 2..6: Object A (small) & Object B (large) continuously present
    for f in range(2, 7):
        dx = (f - 2) * 5
        dets = [
            {"class_id": 0, "class_name": "plastic", "confidence": 0.70 + 0.02 * (f - 2), "x1": 20 + dx, "y1": 20, "x2": 45 + dx, "y2": 40},
            {"class_id": 0, "class_name": "plastic", "confidence": 0.90, "x1": 220 - dx, "y1": 80, "x2": 360 - dx, "y2": 190},
        ]
        res = tracker.update(dets, frame_number=f, fps=10.0)
        assert len(res) == 2
        assert len({r["track_id"] for r in res}) == 2

    # Frame 7: Object A exits, Object C enters
    res7 = tracker.update(
        [
            {"class_id": 0, "class_name": "plastic", "confidence": 0.88, "x1": 200, "y1": 80, "x2": 340, "y2": 190},
            {"class_id": 0, "class_name": "plastic", "confidence": 0.76, "x1": 400, "y1": 180, "x2": 450, "y2": 220},
        ],
        frame_number=7,
        fps=10.0,
    )
    assert len(res7) == 2

    # Frame 8: no detections
    assert tracker.update([], frame_number=8, fps=10.0) == []

    summary = tracker.get_summary(frames_processed=8, fps=10.0)
    assert summary["tracking_enabled"] is True
    assert summary["tracker_name"] == "bytetrack"
    assert summary["total_unique_objects"] == 3
    assert summary["total_frame_detections"] == 12  # 5*2 + 2
    assert summary["active_tracks"] == 0  # Frame 8 had zero active tracks
    assert summary["peak_concurrent_tracks"] == 2
    assert summary["average_track_duration_s"] > 0

    stats_by_id = {t["track_id"]: t for t in summary["track_statistics"]}
    assert stats_by_id[1]["first_frame"] == 2
    assert stats_by_id[1]["last_frame"] == 6
    assert stats_by_id[1]["frames_observed"] == 5
    assert stats_by_id[1]["duration_s"] == pytest.approx(0.50)
    assert stats_by_id[2]["first_frame"] == 2
    assert stats_by_id[2]["last_frame"] == 7
    assert stats_by_id[2]["frames_observed"] == 6
    assert stats_by_id[2]["duration_s"] == pytest.approx(0.60)
    assert summary["size_distribution"]["small"] >= 5
    assert summary["size_distribution"]["large"] >= 6


# 8. Separate video sessions maintain independent track IDs (no cross-upload leakage)
def test_separate_sessions_have_independent_track_ids(tmp_path):
    mock_det = MagicMock()
    mock_det.predict.return_value = {
        "detection_count": 1,
        "detections": [{
            "class_id": 0, "class_name": "plastic", "confidence": 0.91,
            "x1": 80.0, "y1": 60.0, "x2": 180.0, "y2": 150.0,
            "bbox_area": 9000.0, "relative_area": 0.069, "size_category": "large",
        }],
        "inference_time_ms": 15.0,
    }

    src1 = tmp_path / "vid1.mp4"
    src2 = tmp_path / "vid2.mp4"
    _create_synthetic_moving_video(src1, num_frames=4)
    _create_synthetic_moving_video(src2, num_frames=4)

    baseline_path, _ = resolve_model_checkpoint("baseline")
    with patch("ml_pipeline.video_inference.PlasticDetector", return_value=mock_det):
        res1 = process_video(str(baseline_path), str(src1), str(tmp_path / "out1.mp4"))
        res2 = process_video(str(baseline_path), str(src2), str(tmp_path / "out2.mp4"))

    assert res1["total_unique_objects"] == 1
    assert res2["total_unique_objects"] == 1
    assert res1["track_statistics"][0]["track_id"] == 1
    assert res2["track_statistics"][0]["track_id"] == 1  # Reset per video, NOT 2


# 9 & 10. All three registered models + H.264 faststart video playback compatibility
def test_all_three_models_video_tracking_and_h264_output(tmp_path):
    sample_vid = BASE_DIR / "artifacts" / "sample_data" / "synthetic_test.mp4"
    if not sample_vid.exists():
        pytest.skip("synthetic_test.mp4 not present")

    # Trim a fast 10-frame test clip to run all 3 real checkpoints quickly
    cap = cv2.VideoCapture(str(sample_vid))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    clip_path = tmp_path / "clip10.mp4"
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(10):
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
    writer.release()
    cap.release()

    for key in ("baseline", "experiment_b", "grouped_yolov8n"):
        out_mp4 = tmp_path / f"tracked_{key}.mp4"
        res = process_video(
            model_path=key,
            source_path=str(clip_path),
            output_path=str(out_mp4),
            confidence=0.25,
            iou=0.45,
            device="cpu",
            enable_tracking=True,
        )
        assert res["tracking_enabled"] is True
        assert res["tracker_name"] == "bytetrack"
        assert res["frames_processed"] == 10
        assert res["total_detections"] >= 1
        assert res["total_unique_objects"] >= 1
        assert res["total_unique_objects"] <= res["total_detections"]
        assert len(res["track_statistics"]) == res["total_unique_objects"]

        info = inspect_video_file(out_mp4)
        assert info["decodable"] is True
        assert info["has_avc1"] is True
        assert info["faststart"] is True
        assert info["frames"] == 10


# 11. API response fields & backward compatibility
def test_api_video_tracking_response_and_backward_compatibility(tmp_path):
    # Confirm baseline remains default
    health = client.get("/api/v1/health").json()
    assert health["active_model_key"] == "baseline"

    # Confirm image inference unaffected
    img_info = client.get("/api/v1/model-info").json()
    assert img_info["active_model_key"] == "baseline"

    vid_clip = tmp_path / "api_clip.mp4"
    _create_synthetic_moving_video(vid_clip, num_frames=5)

    with open(vid_clip, "rb") as f:
        resp = client.post(
            "/api/v1/predict/video",
            files={"file": ("api_clip.mp4", f, "video/mp4")},
            data={"model_key": "baseline", "confidence": "0.25", "iou": "0.45", "enable_tracking": "true"},
        )
    assert resp.status_code == 200
    payload = resp.json()
    # Original required keys preserved
    for legacy_key in (
        "status", "frames_processed", "total_detections",
        "average_inference_time_ms", "average_processing_time_ms",
        "total_processing_time_s", "processing_fps", "output_video_url", "message",
    ):
        assert legacy_key in payload
    # New Phase 2 tracking keys present
    assert payload["tracking_enabled"] is True
    assert payload["tracker_name"] == "bytetrack"
    assert "total_unique_objects" in payload
    assert "total_frame_detections" in payload
    assert "active_tracks" in payload
    assert "track_statistics" in payload
    assert "size_distribution" in payload
    assert payload["output_video_url"].startswith("/media/")

    # Cleanup generated media file
    out_media = PREDICTIONS_DIR / Path(payload["output_video_url"]).name
    out_media.unlink(missing_ok=True)


# 12. Invalid / corrupt video upload handling & temp file cleanup
def test_api_invalid_and_corrupt_video_uploads_clean_temp_files():
    before_uploads = set(PREDICTIONS_DIR.glob("upload_*")) if PREDICTIONS_DIR.exists() else set()

    bad_ext = client.post(
        "/api/v1/predict/video",
        files={"file": ("notes.txt", io.BytesIO(b"not a video"), "text/plain")},
    )
    assert bad_ext.status_code == 400

    corrupt_mp4 = client.post(
        "/api/v1/predict/video",
        files={"file": ("corrupt.mp4", io.BytesIO(b"\x00\x00\x00\x18corrupted-bytes"), "video/mp4")},
    )
    assert corrupt_mp4.status_code == 400

    after_uploads = set(PREDICTIONS_DIR.glob("upload_*")) if PREDICTIONS_DIR.exists() else set()
    assert after_uploads == before_uploads
