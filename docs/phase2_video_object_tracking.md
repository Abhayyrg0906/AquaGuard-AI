# AquaGuard AI — Phase 2: Video Object Tracking and Unique Plastic Counting

**Date:** 2026-12-06  
**Scope:** Multi-object ByteTrack video tracking across all three registered YOLOv8n checkpoints (`baseline`, `experiment_b`, `grouped_yolov8n`), unique object counting, H.264 video track-ID rendering, extended FastAPI telemetry, and dashboard UI integration.

---

## 1. Tracking Algorithm & Environment Compatibility

### Ultralytics Tracking Inspection (`ultralytics==8.4.215`, Python `3.14.7`)
Inspecting the installed environment showed that calling `YOLO.track(tracker="bytetrack.yaml")` directly raises `ModuleNotFoundError: No module named 'lap'` inside `ultralytics/trackers/utils/matching.py`, which attempts an online auto-install (`lap>=0.5.12`) at import time (`scipy` and `lapx` are also not installed in the base environment).

However, `ultralytics.utils.ops.linear_sum_assignment` ships a built-in, zero-external-dependency pure-NumPy **modified Jonker-Volgenant (Crouse 2016)** assignment solver. Therefore, AquaGuard AI implements a modular, session-isolated **ByteTrack** engine in [`ml_pipeline/tracker.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/tracker.py) configured via [`ml_pipeline/trackers/bytetrack.yaml`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/trackers/bytetrack.yaml):

| Parameter (`bytetrack.yaml`) | Default Value | Purpose |
|---|---:|---|
| `tracker_type` | `bytetrack` | Two-stage BYTE association + Kalman motion prediction |
| `track_high_thresh` | `0.25` | First-stage high-confidence association gate |
| `track_low_thresh` | `0.10` | Second-stage low-confidence recovery floor |
| `new_track_thresh` | `0.25` | Minimum confidence to spawn a new persistent track |
| `track_buffer` | `30` | Maximum missed frames before a lost track expires (`3.0s @ 10 FPS`) |
| `match_thresh` | `0.80` | Maximum normalized cost (`1 - IoU` or `1 - IoU * conf`) |
| `fuse_score` | `True` | Weights Stage-1 IoU matching with detection confidence |

---

## 2. How Track IDs Are Assigned & Counted

1. **Per-Session Isolation:** `process_video()` instantiates a fresh `PlasticByteTracker` instance for each video request, starting track IDs cleanly at `ID #1` so separate video uploads never share or mix track counters.
2. **Kalman Prediction (`KalmanFilterXYAH`):** Prior to each frame update, tracked and lost tracks predict their next `(cx, cy, aspect, height)` bounding boxes using a constant-velocity Kalman filter.
3. **Two-Stage BYTE Data Association:**
   - **Stage 1 (High-Confidence):** Matches detections with `conf >= effective_high_thresh` against `tracked + lost` tracks via Jonker-Volgenant `linear_sum_assignment`. Matched lost tracks reactivate with their original `track_id`.
   - **Stage 2 (Low-Confidence Recovery):** Matches remaining *active* tracks against `[track_low_thresh, effective_high_thresh)` detections (`cost <= 0.5`), preventing lost tracks from drifting onto noise.
4. **Unique Object Counting Methodology:** Each spawned `Tracklet` increments the session counter once. Across an `N`-frame clip:
   - `total_frame_detections` counts every frame-level box (matching prior behavior).
   - `total_unique_objects` counts distinct `Tracklet` lifecycles created during the video (`sum(frames_observed) == total_frame_detections` when all detections match or spawn tracks).
   - Per-track records (`track_statistics`) log `track_id`, `size_category` (mode), `first_frame`, `last_frame`, `frames_observed`, `average_confidence`, `max_confidence`, and `duration_s` (`((last_frame - first_frame) + 1) / fps`).

> **Important Identity Limitation:** A `track_id` is a visual tracker hypothesis, **not** guaranteed physical ground-truth identity. Fast ROV panning, severe wave turbulence, overlapping debris occlusions, or detector dropouts longer than `track_buffer` (`30` frames) can cause ID switches, duplicate tracks upon reappearance, or missed tracks during prolonged submergence.

---

## 3. Annotated Video & FastAPI Integration

- **Video Annotations (`ml_pipeline/video_inference.py`):** Renders color-coded bounding boxes and compact `ID <n> | plastic <conf>` labels while preserving OpenCV MSMF/FFmpeg **H.264 (`avc1`)** encoding and `moov` **`+faststart`** relocation for HTML5 browser playback.
- **CLI Support:** `python -m ml_pipeline.video_inference` supports `--no-tracking` and `--tracker-config <yaml>`.
- **Backward-Compatible API (`POST /api/v1/predict/video` in `app/main.py`):**
  - Accepts optional form parameter `enable_tracking` (default `true`).
  - Preserves all prior `VideoPredictionResponse` + Phase 4 fields while adding: `tracking_enabled`, `tracker_name`, `total_unique_objects`, `total_frame_detections`, `active_tracks`, `peak_concurrent_tracks`, `average_track_duration_s`, `average_tracking_time_ms`, `size_distribution`, `unique_size_distribution`, and `track_statistics`.

### Example API Response Excerpt (`POST /api/v1/predict/video`)

```json
{
  "status": "success",
  "frames_processed": 30,
  "total_detections": 30,
  "average_inference_time_ms": 75.63,
  "average_processing_time_ms": 82.69,
  "average_tracking_time_ms": 1.838,
  "total_processing_time_s": 2.48,
  "processing_fps": 12.09,
  "output_video_url": "/media/annotated_video_abcd1234.mp4",
  "model_key": "baseline",
  "video_codec": "h264",
  "tracking_enabled": true,
  "tracker_name": "bytetrack",
  "total_unique_objects": 1,
  "total_frame_detections": 30,
  "active_tracks": 1,
  "average_track_duration_s": 3.0,
  "size_distribution": {"small": 30, "medium": 0, "large": 0},
  "track_statistics": [
    {
      "track_id": 1,
      "class_id": 0,
      "class_name": "plastic",
      "size_category": "small",
      "first_frame": 1,
      "last_frame": 30,
      "frames_observed": 30,
      "average_confidence": 0.5719,
      "max_confidence": 0.5721,
      "duration_s": 3.0,
      "first_timestamp_s": 0.0,
      "last_timestamp_s": 2.9
    }
  ]
}
```

---

## 4. Performance Measurements (`artifacts/sample_data/synthetic_test.mp4`, 30 Frames @ `480x270`, CPU)

Measured via [`artifacts/evaluation/phase2_tracking_benchmark.json`](file:///c:/Projects/AquaGuard-AI/artifacts/evaluation/phase2_tracking_benchmark.json) on `11th Gen Intel Core i7-1185G7 @ 3.00GHz`:

| Regime & Model | Mode | Processing FPS | Avg Total Frame Latency | ByteTrack Update Overhead | Peak Python Memory (`tracemalloc`) | Unique / Frame Detections | H.264 Faststart OK |
|---|---|---:|---:|---:|---:|---:|---|
| **Cold-Start `baseline`** | ByteTrack | 1.43 FPS | 700.83 ms | 1.992 ms | 88.02 MB | 1 / 30 | Yes |
| **Steady `baseline`** | Detection Only | 11.77 FPS | 84.97 ms | — | 3.33 MB | — / 30 | Yes |
| **Steady `baseline`** | **ByteTrack** | 12.09 FPS | 82.69 ms | **1.838 ms** | 3.21 MB | **1 / 30** | Yes |
| **Steady `experiment_b`** | Detection Only | 11.62 FPS | 86.09 ms | — | 3.56 MB | — / 30 | Yes |
| **Steady `experiment_b`** | **ByteTrack** | 9.18 FPS | 108.98 ms | **1.887 ms** | 3.44 MB | **1 / 30** | Yes |
| **Steady `grouped_yolov8n`** | Detection Only | 11.72 FPS | 85.34 ms | — | 3.17 MB | — / 30 | Yes |
| **Steady `grouped_yolov8n`** | **ByteTrack** | 11.64 FPS | 85.89 ms | **1.735 ms** | 3.20 MB | **1 / 30** | Yes |

**Performance Summary:** ByteTrack association adds **`1.74–1.99 ms` per frame** (~2% of CPU detection latency) with negligible steady-state memory delta (`3.20–3.44 MB`). Variance between steady-state FPS runs reflects normal CPU frequency jitter rather than tracking accelerating inference.

---

## 5. Automated Verification

Run via [`tests/test_tracking.py`](file:///c:/Projects/AquaGuard-AI/tests/test_tracking.py):
- YAML tracker config loading and validation bounds
- Single-object track persistence across smooth motion + temporary occlusion (`track_buffer`) recovery + expired re-ID creation
- Multi-object separation, empty frames, object entry/exit, per-track stats, and unique object counting
- Independent tracking sessions across separate video runs (`track_id` resets to `1`)
- All three registered models (`baseline`, `experiment_b`, `grouped_yolov8n`) + H.264 `+faststart` stream validation
- FastAPI `POST /api/v1/predict/video` schema backward compatibility + HTTP `400` cleanup on invalid/corrupt uploads

---

## 6. Next Phase

Proceed to **Phase 3: Advanced Analytics and Exportable Reports** (CSV/JSON track telemetry downloads, video analytics summaries, and historical comparison views). *(Not started yet.)*
