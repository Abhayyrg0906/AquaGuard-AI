"""AquaGuard AI — Phase 3: Video Session Analytics & Exportable Reports.

Reuses Phase 2 video inference and ByteTrack telemetry to provide:
1. Bounded thread-safe in-memory session storage (sanitized, without server paths).
2. Deterministic analytics aggregation (detections/active tracks timeline,
   size distribution, track duration histogram, confidence histogram).
3. Downloadable CSV, JSON, and self-contained HTML research reports.
"""

from __future__ import annotations

import csv
import html
import io
import re
import threading
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

SAFE_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
MAX_STORED_SESSIONS = 32

KNOWN_LIMITATIONS: List[str] = [
    "Single-class YOLOv8n detector ('plastic' class ID 0); 'small', 'medium', and 'large' labels are geometric post-processing area descriptors.",
    "ByteTrack track IDs represent visual motion/IoU associations, not guaranteed physical ground-truth identity; heavy occlusion, turbulence, or dropouts exceeding track_buffer frames may trigger ID switches or duplicate tracks.",
    "Default Baseline and Experiment B checkpoints were trained on the original TrashCan split with ROV video-sequence overlap; Grouped-Split YOLOv8n measures zero-leakage generalization.",
    "CPU sequential throughput varies between cold-start and steady-state runs and is below real-time HD edge rates.",
]


def _csv_safe_cell(value: Any) -> Any:
    """Neutralizes spreadsheet formula injection on string cells."""
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{value}"
    return value


def _sanitize_source_name(source: Optional[str]) -> str:
    """Strips directory components so exported files never leak server filesystem paths."""
    raw = str(source or "video_session").strip()
    if not raw:
        return "video_session"
    return Path(raw).name or "video_session"


def compute_video_analytics(session_data: Dict[str, Any]) -> Dict[str, Any]:
    """Aggregates visualization-ready distributions cleanly from existing session metrics."""
    tracks: List[Dict[str, Any]] = list(session_data.get("track_statistics") or [])
    timeline: List[Dict[str, Any]] = list(session_data.get("frame_timeline") or [])
    size_dist: Dict[str, int] = dict(session_data.get("size_distribution") or {"small": 0, "medium": 0, "large": 0})
    unique_size_dist: Dict[str, int] = dict(
        session_data.get("unique_size_distribution") or {"small": 0, "medium": 0, "large": 0}
    )

    # Duration bins computed strictly from observed track durations
    duration_bins = [
        {"label": "<= 0.5s", "count": 0},
        {"label": "0.5–1.5s", "count": 0},
        {"label": "1.5–3.0s", "count": 0},
        {"label": "> 3.0s", "count": 0},
    ]
    for trk in tracks:
        dur = float(trk.get("duration_s", 0.0) or 0.0)
        if dur <= 0.5:
            duration_bins[0]["count"] += 1
        elif dur <= 1.5:
            duration_bins[1]["count"] += 1
        elif dur <= 3.0:
            duration_bins[2]["count"] += 1
        else:
            duration_bins[3]["count"] += 1

    # Confidence histogram across tracked objects (mean confidence per track)
    confidence_bins = [
        {"label": "0.00–0.25", "count": 0},
        {"label": "0.25–0.50", "count": 0},
        {"label": "0.50–0.75", "count": 0},
        {"label": "0.75–1.00", "count": 0},
    ]
    for trk in tracks:
        conf = float(trk.get("average_confidence", 0.0) or 0.0)
        if conf < 0.25:
            confidence_bins[0]["count"] += 1
        elif conf < 0.50:
            confidence_bins[1]["count"] += 1
        elif conf < 0.75:
            confidence_bins[2]["count"] += 1
        else:
            confidence_bins[3]["count"] += 1

    peak_detections_per_frame = max((int(pt.get("detections", 0)) for pt in timeline), default=0)
    frames_with_detections = sum(1 for pt in timeline if int(pt.get("detections", 0)) > 0)

    return {
        "timeline": timeline,
        "has_timeline": len(timeline) > 0,
        "peak_detections_per_frame": int(peak_detections_per_frame),
        "frames_with_detections": int(frames_with_detections),
        "size_distribution": {
            "small": int(size_dist.get("small", 0)),
            "medium": int(size_dist.get("medium", 0)),
            "large": int(size_dist.get("large", 0)),
        },
        "unique_size_distribution": {
            "small": int(unique_size_dist.get("small", 0)),
            "medium": int(unique_size_dist.get("medium", 0)),
            "large": int(unique_size_dist.get("large", 0)),
        },
        "duration_histogram": duration_bins,
        "confidence_histogram": confidence_bins,
    }


def sanitize_session_payload(raw_session: Dict[str, Any], session_id: Optional[str] = None) -> Dict[str, Any]:
    """Creates a clean, path-free session dictionary suitable for storage and export."""
    sid = session_id or str(raw_session.get("session_id") or uuid.uuid4().hex[:12])
    if not SAFE_SESSION_ID_RE.match(sid):
        raise ValueError("Invalid session_id format.")

    frames_processed = int(raw_session.get("frames_processed", 0) or 0)
    total_frame_detections = int(
        raw_session.get("total_frame_detections", raw_session.get("total_detections", 0)) or 0
    )
    video_meta = dict(raw_session.get("video_metadata") or {})
    if "width" not in video_meta:
        video_meta["width"] = None
    if "height" not in video_meta:
        video_meta["height"] = None
    if "source_fps" not in video_meta:
        video_meta["source_fps"] = None
    if "duration_s" not in video_meta:
        video_meta["duration_s"] = None
    video_meta["codec"] = str(raw_session.get("video_codec") or video_meta.get("codec") or "h264")

    track_stats = [
        {
            "track_id": int(t.get("track_id", idx + 1)),
            "class_id": int(t.get("class_id", 0)),
            "class_name": str(t.get("class_name", "plastic")),
            "size_category": str(t.get("size_category", "medium")),
            "first_frame": int(t.get("first_frame", 0)),
            "last_frame": int(t.get("last_frame", 0)),
            "frames_observed": int(t.get("frames_observed", 0)),
            "detection_count": int(t.get("detection_count", t.get("frames_observed", 0))),
            "average_confidence": float(t.get("average_confidence", 0.0)),
            "max_confidence": float(t.get("max_confidence", t.get("average_confidence", 0.0))),
            "duration_s": float(t.get("duration_s", 0.0)),
        }
        for idx, t in enumerate(raw_session.get("track_statistics") or [])
    ]

    normalized: Dict[str, Any] = {
        "session_id": sid,
        "created_at": str(raw_session.get("created_at") or datetime.now(timezone.utc).isoformat()),
        "source": _sanitize_source_name(raw_session.get("source")),
        "model_key": str(raw_session.get("model_key") or "baseline"),
        "model_label": str(raw_session.get("model_label") or raw_session.get("model_key") or "YOLOv8n"),
        "confidence_threshold": float(raw_session.get("confidence_threshold", 0.25) or 0.25),
        "iou_threshold": float(raw_session.get("iou_threshold", 0.45) or 0.45),
        "video_metadata": video_meta,
        "tracking_enabled": bool(raw_session.get("tracking_enabled", True)),
        "tracker_name": str(raw_session.get("tracker_name") or ("bytetrack" if raw_session.get("tracking_enabled", True) else "none")),
        "frames_processed": frames_processed,
        "total_frame_detections": total_frame_detections,
        "total_unique_objects": int(raw_session.get("total_unique_objects", len(track_stats)) or 0),
        "active_tracks": int(raw_session.get("active_tracks", 0) or 0),
        "peak_concurrent_tracks": int(raw_session.get("peak_concurrent_tracks", 0) or 0),
        "average_track_duration_s": float(raw_session.get("average_track_duration_s", 0.0) or 0.0),
        "processing_fps": float(raw_session.get("processing_fps", 0.0) or 0.0),
        "average_inference_time_ms": float(raw_session.get("average_inference_time_ms", 0.0) or 0.0),
        "average_processing_time_ms": float(raw_session.get("average_processing_time_ms", 0.0) or 0.0),
        "average_tracking_time_ms": float(raw_session.get("average_tracking_time_ms", 0.0) or 0.0),
        "total_processing_time_s": float(raw_session.get("total_processing_time_s", 0.0) or 0.0),
        "size_distribution": dict(raw_session.get("size_distribution") or {"small": 0, "medium": 0, "large": 0}),
        "unique_size_distribution": dict(
            raw_session.get("unique_size_distribution") or {"small": 0, "medium": 0, "large": 0}
        ),
        "track_statistics": track_stats,
        "frame_timeline": list(raw_session.get("frame_timeline") or []),
        "output_video_url": raw_session.get("output_video_url"),
    }
    normalized["analytics"] = compute_video_analytics(normalized)
    return normalized


class VideoSessionStore:
    """Thread-safe bounded in-memory registry of completed video analysis sessions."""

    def __init__(self, max_sessions: int = MAX_STORED_SESSIONS) -> None:
        self._lock = threading.Lock()
        self._sessions: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._max_sessions = max(1, int(max_sessions))

    def save_session(self, raw_session: Dict[str, Any], session_id: Optional[str] = None) -> Dict[str, Any]:
        clean = sanitize_session_payload(raw_session, session_id=session_id)
        sid = clean["session_id"]
        with self._lock:
            if sid in self._sessions:
                self._sessions.move_to_end(sid)
            self._sessions[sid] = clean
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
        return clean

    def get_session(self, session_id: str) -> Dict[str, Any]:
        if not session_id or not SAFE_SESSION_ID_RE.match(session_id):
            raise ValueError(f"Invalid session identifier '{session_id}'.")
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Video analysis session '{session_id}' not found or expired.")
            return dict(self._sessions[session_id])

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()


SESSION_STORE = VideoSessionStore()


def generate_tracks_csv(session: Dict[str, Any]) -> str:
    """Generates RFC-4180 CSV export of per-track metrics for a video session."""
    clean = sanitize_session_payload(session, session_id=session.get("session_id"))
    fieldnames = [
        "track_id",
        "class_name",
        "size_category",
        "first_frame",
        "last_frame",
        "frames_tracked",
        "detection_count",
        "average_confidence",
        "max_confidence",
        "track_duration_s",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for trk in clean["track_statistics"]:
        writer.writerow(
            {
                "track_id": trk["track_id"],
                "class_name": _csv_safe_cell(trk["class_name"]),
                "size_category": _csv_safe_cell(trk["size_category"]),
                "first_frame": trk["first_frame"],
                "last_frame": trk["last_frame"],
                "frames_tracked": trk["frames_observed"],
                "detection_count": trk["detection_count"],
                "average_confidence": round(float(trk["average_confidence"]), 4),
                "max_confidence": round(float(trk["max_confidence"]), 4),
                "track_duration_s": round(float(trk["duration_s"]), 2),
            }
        )
    return buf.getvalue()


def generate_session_json(session: Dict[str, Any]) -> Dict[str, Any]:
    """Builds structured, sanitized JSON export for a completed video analysis session."""
    clean = sanitize_session_payload(session, session_id=session.get("session_id"))
    return {
        "session_id": clean["session_id"],
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "source": clean["source"],
        "video_metadata": clean["video_metadata"],
        "model": {
            "model_key": clean["model_key"],
            "model_label": clean["model_label"],
            "confidence_threshold": clean["confidence_threshold"],
            "iou_threshold": clean["iou_threshold"],
        },
        "tracker": {
            "tracking_enabled": clean["tracking_enabled"],
            "tracker_name": clean["tracker_name"],
        },
        "summary": {
            "total_frames": clean["frames_processed"],
            "total_frame_detections": clean["total_frame_detections"],
            "total_unique_tracks": clean["total_unique_objects"],
            "active_tracks": clean["active_tracks"],
            "peak_concurrent_tracks": clean["peak_concurrent_tracks"],
            "average_track_duration_s": clean["average_track_duration_s"],
        },
        "performance": {
            "processing_fps": clean["processing_fps"],
            "average_inference_time_ms": clean["average_inference_time_ms"],
            "average_processing_time_ms": clean["average_processing_time_ms"],
            "average_tracking_time_ms": clean["average_tracking_time_ms"],
            "total_processing_time_s": clean["total_processing_time_s"],
        },
        "size_distribution": clean["size_distribution"],
        "unique_size_distribution": clean["unique_size_distribution"],
        "analytics": clean["analytics"],
        "track_statistics": clean["track_statistics"],
        "limitations": KNOWN_LIMITATIONS,
    }


def _svg_bar_panel(title: str, items: List[Dict[str, Any]], bar_color: str) -> str:
    """Renders a lightweight self-contained horizontal/vertical SVG bar chart for HTML reports."""
    width, height = 460, 180
    pad_l, pad_r, pad_t, pad_b = 42, 16, 20, 34
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    max_val = max((int(it["count"]) for it in items), default=0)

    if not items or max_val == 0:
        return (
            f'<div class="chart-box"><h4>{html.escape(title)}</h4>'
            '<p class="empty-msg">No tracked objects recorded for this metric.</p></div>'
        )

    parts = [f'<div class="chart-box"><h4>{html.escape(title)}</h4><svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">']
    for step in (0.0, 0.5, 1.0):
        y = pad_t + plot_h * (1.0 - step)
        tick_val = int(round(max_val * step))
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#CBD5E1" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{y + 4:.1f}" text-anchor="end" fill="#64748B" font-size="10">{tick_val}</text>')

    group_w = plot_w / len(items)
    bar_w = min(44.0, group_w * 0.56)
    for idx, it in enumerate(items):
        val = int(it["count"])
        cx = pad_l + group_w * idx + group_w / 2.0
        bh = (val / max_val) * plot_h if val > 0 else 0.0
        bx = cx - bar_w / 2.0
        by = pad_t + plot_h - bh
        if bh > 0:
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{bar_color}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{by - 4:.1f}" text-anchor="middle" fill="#0F172A" font-size="10" font-weight="700">{val}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{height - 10}" text-anchor="middle" fill="#475569" font-size="10">{html.escape(str(it["label"]))}</text>')

    parts.append("</svg></div>")
    return "".join(parts)


def generate_html_report(session: Dict[str, Any]) -> str:
    """Generates a self-contained HTML research summary report suitable for archiving or printing to PDF."""
    payload = generate_session_json(session)
    vmeta = payload["video_metadata"]
    summary = payload["summary"]
    perf = payload["performance"]
    analytics = payload["analytics"]
    tracks = payload["track_statistics"]
    size_dist = payload["size_distribution"]

    dims = f"{vmeta.get('width')}x{vmeta.get('height')}" if vmeta.get("width") and vmeta.get("height") else "Unknown"
    fps_str = f"{vmeta.get('source_fps')} FPS" if vmeta.get("source_fps") is not None else "Unknown"
    dur_str = f"{vmeta.get('duration_s')} s" if vmeta.get("duration_s") is not None else "Unknown"
    trk_status = f"Enabled ({payload['tracker']['tracker_name']})" if payload["tracker"]["tracking_enabled"] else "Disabled (Detection Only)"

    size_chart = _svg_bar_panel(
        "Detection Size Distribution",
        [
            {"label": "Small (<1%)", "count": size_dist.get("small", 0)},
            {"label": "Medium (1-5%)", "count": size_dist.get("medium", 0)},
            {"label": "Large (>5%)", "count": size_dist.get("large", 0)},
        ],
        "#168C79",
    )
    dur_chart = _svg_bar_panel("Track Duration Distribution", analytics["duration_histogram"], "#2B6CB0")

    if tracks:
        rows_html = "".join(
            f"<tr>"
            f"<td>ID #{int(t['track_id'])}</td>"
            f"<td>{html.escape(str(t['size_category']))}</td>"
            f"<td>{int(t['first_frame'])}</td>"
            f"<td>{int(t['last_frame'])}</td>"
            f"<td>{int(t['frames_observed'])}</td>"
            f"<td>{float(t['average_confidence']) * 100:.1f}%</td>"
            f"<td>{float(t['duration_s']):.2f} s</td>"
            f"</tr>"
            for t in tracks
        )
        track_table = (
            "<table><thead><tr><th>Track ID</th><th>Size</th><th>First Frame</th><th>Last Frame</th>"
            "<th>Frames Tracked</th><th>Avg Confidence</th><th>Duration</th></tr></thead>"
            f"<tbody>{rows_html}</tbody></table>"
        )
    else:
        track_table = '<p class="empty-msg">No tracked objects recorded in this session.</p>'

    lim_items = "".join(f"<li>{html.escape(item)}</li>" for item in payload["limitations"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AquaGuard AI — Video Analysis Report ({html.escape(payload['session_id'])})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #162028; background: #F5F7F9; margin: 0; padding: 28px; line-height: 1.5; }}
  .container {{ max-width: 980px; margin: 0 auto; background: #FFFFFF; border: 1px solid #D5DFE6; border-radius: 10px; padding: 28px 32px; }}
  header {{ display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 2px solid #E4ECF1; padding-bottom: 16px; margin-bottom: 20px; gap: 16px; flex-wrap: wrap; }}
  h1 {{ margin: 0 0 4px 0; font-size: 1.45rem; color: #111820; }}
  .subtitle {{ color: #536574; font-size: 0.9rem; margin: 0; }}
  .meta-tag {{ background: #E9F5F2; color: #127060; padding: 5px 10px; border-radius: 6px; font-size: 0.82rem; font-weight: 600; }}
  h2 {{ font-size: 1.05rem; margin: 24px 0 10px 0; color: #18232D; border-left: 3px solid #168C79; padding-left: 10px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: #F8FAFB; border: 1px solid #DCE5EC; border-radius: 8px; padding: 12px; }}
  .kpi-label {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; color: #5C6F7E; font-weight: 700; display: block; }}
  .kpi-val {{ font-size: 1.2rem; font-weight: 700; color: #111820; font-family: ui-monospace, Consolas, monospace; }}
  .props-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 8px 18px; background: #F8FAFB; border: 1px solid #DCE5EC; border-radius: 8px; padding: 14px; font-size: 0.86rem; }}
  .charts-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; margin-top: 10px; }}
  .chart-box {{ border: 1px solid #DCE5EC; border-radius: 8px; padding: 12px; background: #FFFFFF; }}
  .chart-box h4 {{ margin: 0 0 8px 0; font-size: 0.9rem; color: #18232D; }}
  .chart-box svg {{ width: 100%; height: auto; display: block; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.85rem; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #E2E8EE; }}
  th {{ background: #F1F5F8; font-size: 0.75rem; text-transform: uppercase; color: #4A5B68; }}
  .empty-msg {{ color: #64748B; font-style: italic; font-size: 0.86rem; }}
  ul {{ margin: 6px 0 0 18px; padding: 0; font-size: 0.86rem; color: #3D4E5B; }}
  li {{ margin-bottom: 6px; }}
  footer {{ margin-top: 24px; padding-top: 12px; border-top: 1px solid #E4ECF1; font-size: 0.78rem; color: #64748B; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }}
  @media print {{ body {{ background: #FFFFFF; padding: 0; }} .container {{ border: none; padding: 0; }} }}
</style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>AquaGuard AI — Video Analysis &amp; Tracking Report</h1>
        <p class="subtitle">Source: <strong>{html.escape(payload['source'])}</strong> &bull; Session: <code>{html.escape(payload['session_id'])}</code></p>
      </div>
      <span class="meta-tag">{html.escape(payload['model']['model_label'])}</span>
    </header>

    <div class="kpi-grid">
      <div class="kpi"><span class="kpi-label">Unique Objects</span><span class="kpi-val">{summary['total_unique_tracks']}</span></div>
      <div class="kpi"><span class="kpi-label">Frame Detections</span><span class="kpi-val">{summary['total_frame_detections']}</span></div>
      <div class="kpi"><span class="kpi-label">Frames Processed</span><span class="kpi-val">{summary['total_frames']}</span></div>
      <div class="kpi"><span class="kpi-label">Avg Track Duration</span><span class="kpi-val">{summary['average_track_duration_s']:.2f} s</span></div>
      <div class="kpi"><span class="kpi-label">Processing FPS</span><span class="kpi-val">{perf['processing_fps']:.2f} FPS</span></div>
      <div class="kpi"><span class="kpi-label">Avg Frame Latency</span><span class="kpi-val">{perf['average_processing_time_ms']:.2f} ms</span></div>
    </div>

    <h2>Video, Model &amp; Tracker Properties</h2>
    <div class="props-grid">
      <div><strong>Resolution:</strong> {html.escape(dims)}</div>
      <div><strong>Source FPS:</strong> {html.escape(fps_str)}</div>
      <div><strong>Clip Duration:</strong> {html.escape(dur_str)}</div>
      <div><strong>Codec:</strong> {html.escape(str(vmeta.get('codec', 'h264')))}</div>
      <div><strong>Model Key:</strong> {html.escape(payload['model']['model_key'])}</div>
      <div><strong>Thresholds:</strong> conf {payload['model']['confidence_threshold']:.2f} / IoU {payload['model']['iou_threshold']:.2f}</div>
      <div><strong>Tracking Status:</strong> {html.escape(trk_status)}</div>
      <div><strong>Peak Concurrent Tracks:</strong> {summary['peak_concurrent_tracks']}</div>
    </div>

    <h2>Analytics Summary</h2>
    <div class="charts-row">
      {size_chart}
      {dur_chart}
    </div>

    <h2>Tracked Plastic Objects</h2>
    {track_table}

    <h2>Important Limitations &amp; Methodology Notes</h2>
    <ul>{lim_items}</ul>

    <footer>
      <span>Generated by AquaGuard AI Analytics Module</span>
      <span>Timestamp (UTC): {html.escape(payload['exported_at'])}</span>
    </footer>
  </div>
</body>
</html>
"""
