# AquaGuard AI — Phase 3: Advanced Analytics & Exportable Reports

**Date:** 2026-12-06  
**Scope:** Reusing ByteTrack and video-inference telemetry to power bounded in-memory session storage, theme-aware session analytics visualizations, downloadable CSV/JSON exports, and self-contained printable HTML research reports.

---

## 1. Module Overview (`ml_pipeline/analytics_export.py`)

Rather than duplicating detection or tracking math, Phase 3 directly consumes the metrics produced by [`ml_pipeline/video_inference.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/video_inference.py) and [`ml_pipeline/tracker.py`](file:///c:/Projects/AquaGuard-AI/ml_pipeline/tracker.py):

- **Frame Timeline Capture:** `PlasticByteTracker.update()` (and the detection-only fallback path in `process_video()`) records per-frame `{frame, timestamp_s, detections, active_tracks}` into `frame_timeline`.
- **Session Registry (`VideoSessionStore`):** Bounded thread-safe `OrderedDict` store (`MAX_STORED_SESSIONS = 32`) assigning an opaque `session_id` to every completed `POST /api/v1/predict/video` response.
- **Sanitization Policy:** Directory paths on source filenames are stripped via `_sanitize_source_name()` and local server filesystem paths (`model_path`, `output_path`) are excluded from stored/exported payloads. String CSV fields are guarded against spreadsheet formula injection (`=`, `+`, `-`, `@`).

---

## 2. Export Formats & API Endpoints (`app/main.py`)

| Method & Endpoint | Content Type | Download Filename | Purpose |
|---|---|---|---|
| `GET /api/v1/video/sessions/{session_id}/analytics` | `application/json` | — | Returns sanitized session analytics, histograms, and metadata JSON |
| `GET /api/v1/video/sessions/{session_id}/export/csv` | `text/csv; charset=utf-8` | `aquaguard_tracks_<session_id>.csv` | Downloads per-track table as RFC-4180 CSV |
| `GET /api/v1/video/sessions/{session_id}/export/json` | `application/json; charset=utf-8` | `aquaguard_analytics_<session_id>.json` | Downloads full session summary, distributions, and track metrics |
| `GET /api/v1/video/sessions/{session_id}/report` | `text/html; charset=utf-8` | `aquaguard_report_<session_id>.html` | Downloads self-contained, print-to-PDF-ready HTML research report |

Validation behavior:
- Malformed `session_id` values return HTTP `400`.
- Missing or expired sessions return HTTP `404`.
- Sessions with zero detections or `enable_tracking=false` return valid header-only CSV files, zeroed histogram buckets, and clear empty-state HTML report sections.

---

## 3. Export Schemas

### CSV Export Columns
`track_id`, `class_name`, `size_category`, `first_frame`, `last_frame`, `frames_tracked`, `detection_count`, `average_confidence`, `max_confidence`, `track_duration_s`

### JSON Export Structure (Sanitized Example)
```json
{
  "session_id": "a1b2c3d4e5f6",
  "exported_at": "2026-12-06T00:45:00+00:00",
  "source": "synthetic_test.mp4",
  "video_metadata": {"width": 480, "height": 270, "source_fps": 10.0, "duration_s": 3.0, "codec": "h264"},
  "model": {"model_key": "baseline", "model_label": "Original Baseline (YOLOv8n, 10 Epochs)", "confidence_threshold": 0.25, "iou_threshold": 0.45},
  "tracker": {"tracking_enabled": true, "tracker_name": "bytetrack"},
  "summary": {"total_frames": 30, "total_frame_detections": 30, "total_unique_tracks": 1, "active_tracks": 1, "peak_concurrent_tracks": 1, "average_track_duration_s": 3.0},
  "performance": {"processing_fps": 12.09, "average_inference_time_ms": 75.63, "average_processing_time_ms": 82.69, "average_tracking_time_ms": 1.838, "total_processing_time_s": 2.48},
  "size_distribution": {"small": 30, "medium": 0, "large": 0},
  "unique_size_distribution": {"small": 1, "medium": 0, "large": 0},
  "analytics": {
    "has_timeline": true,
    "peak_detections_per_frame": 1,
    "frames_with_detections": 30,
    "duration_histogram": [{"label": "<= 0.5s", "count": 0}, {"label": "0.5–1.5s", "count": 0}, {"label": "1.5–3.0s", "count": 1}, {"label": "> 3.0s", "count": 0}],
    "confidence_histogram": [{"label": "0.00–0.25", "count": 0}, {"label": "0.25–0.50", "count": 0}, {"label": "0.50–0.75", "count": 1}, {"label": "0.75–1.00", "count": 0}]
  },
  "track_statistics": [],
  "limitations": ["..."]
}
```

---

## 4. Dashboard Visualizations (`app/static/js/charts.js` & `app/templates/index.html`)

Added four responsive, SVG-based, Dark/Light theme-reactive visualizations inside the **Video Analysis** results panel (`#video-analytics-section`):
1. **Detections & Active Tracks Over Time (`#chart-video-timeline`):** Multi-series frame polyline comparing frame detections against active ByteTrack trajectories.
2. **Object Size Distribution (`#chart-video-sizes`):** Grouped comparison of frame-level detections vs unique tracked objects across `Small (<1%)`, `Medium (1–5%)`, and `Large (>5%)`.
3. **Track Duration Distribution (`#chart-video-durations`):** Histogram across `<= 0.5s`, `0.5–1.5s`, `1.5–3.0s`, and `> 3.0s`.
4. **Track Confidence Distribution (`#chart-video-confidences`):** Histogram of per-track average YOLOv8n confidence across `[0.00–0.25)`, `[0.25–0.50)`, `[0.50–0.75)`, `[0.75–1.00]`.

All charts render explicit informative empty states when data is absent and automatically re-theme when toggling Dark ↔ Light mode.

---

## 5. Known Limitations

1. **Volatile In-Memory Session Store:** Sessions live in a bounded process-local store (`32` sessions max); restarting the FastAPI server clears prior `session_id` export links (historical client logs stay in browser `localStorage`).
2. **HTML Report Format Over Native PDF Binary:** Generated reports are self-contained HTML+SVG documents (which open natively and print/save cleanly to PDF in any browser) to avoid adding heavy native PDF/Chromium runtime dependencies.
3. **Timeline Fidelity:** Per-frame charts strictly visualize real captured frames (`frame_timeline`) without interpolation.
