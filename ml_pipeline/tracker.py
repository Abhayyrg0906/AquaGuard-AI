"""AquaGuard AI — Phase 2: Video Object Tracking (ByteTrack).

Provides a dependency-light, deterministic ByteTrack implementation aligned
with Ultralytics `bytetrack.yaml` parameters and backed by Ultralytics'
pure-NumPy Jonker-Volgenant `linear_sum_assignment` solver so tracking works
offline without requiring the optional `lap` or `scipy` C-extension packages.

Note on identity semantics:
Assigned track IDs represent frame-to-frame visual association hypotheses
("tracker identities"), not guaranteed physical ground-truth identities.
Severe occlusion, rapid ROV camera panning, or confidence dropouts exceeding
`track_buffer` frames can still cause ID switches, duplicate IDs, or missed
tracks.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import yaml
from ultralytics.utils.ops import linear_sum_assignment

from ml_pipeline.config import BASE_DIR
from ml_pipeline.inference import compute_size_category

logger = logging.getLogger(__name__)

DEFAULT_TRACKER_CONFIG_PATH = BASE_DIR / "ml_pipeline" / "trackers" / "bytetrack.yaml"


@dataclass
class TrackerConfig:
    """Configuration for two-stage ByteTrack association."""

    tracker_type: str = "bytetrack"
    track_high_thresh: float = 0.25
    track_low_thresh: float = 0.10
    new_track_thresh: float = 0.25
    track_buffer: int = 30
    match_thresh: float = 0.80
    fuse_score: bool = True

    def validate(self) -> "TrackerConfig":
        """Validates tracker parameter bounds."""
        if self.tracker_type.strip().lower() != "bytetrack":
            raise ValueError(f"Unsupported tracker_type '{self.tracker_type}'. Expected 'bytetrack'.")
        for name in ("track_high_thresh", "track_low_thresh", "new_track_thresh", "match_thresh"):
            val = float(getattr(self, name))
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0.0, 1.0], got {val}")
        if self.track_low_thresh > self.track_high_thresh:
            raise ValueError(
                f"track_low_thresh ({self.track_low_thresh}) cannot exceed track_high_thresh ({self.track_high_thresh})"
            )
        if int(self.track_buffer) < 1:
            raise ValueError(f"track_buffer must be >= 1, got {self.track_buffer}")
        return self


def load_tracker_config(config_path: Optional[Union[str, Path]] = None) -> TrackerConfig:
    """Loads and validates ByteTrack settings from a YAML file."""
    target = Path(config_path) if config_path is not None else DEFAULT_TRACKER_CONFIG_PATH
    if not target.is_absolute():
        target = (BASE_DIR / target).resolve()
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"Tracker configuration file not found: {target}")

    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Tracker configuration must be a YAML mapping: {target}")

    cfg = TrackerConfig(
        tracker_type=str(raw.get("tracker_type", "bytetrack")).strip().lower(),
        track_high_thresh=float(raw.get("track_high_thresh", 0.25)),
        track_low_thresh=float(raw.get("track_low_thresh", 0.10)),
        new_track_thresh=float(raw.get("new_track_thresh", 0.25)),
        track_buffer=int(raw.get("track_buffer", 30)),
        match_thresh=float(raw.get("match_thresh", 0.80)),
        fuse_score=bool(raw.get("fuse_score", True)),
    )
    return cfg.validate()


class KalmanFilterXYAH:
    """Constant-velocity Kalman filter over bounding-box state (cx, cy, aspect, h)."""

    def __init__(self) -> None:
        ndim, dt = 4, 1.0
        self._motion_mat = np.eye(2 * ndim, 2 * ndim, dtype=np.float64)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim, dtype=np.float64)
        self._std_weight_position = 1.0 / 20.0
        self._std_weight_velocity = 1.0 / 160.0

    def initiate(self, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Creates initial state mean and covariance from an unassociated detection."""
        mean_pos = measurement.astype(np.float64)
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        h = max(float(measurement[3]), 1.0)
        std = [
            2 * self._std_weight_position * h,
            2 * self._std_weight_position * h,
            1e-2,
            2 * self._std_weight_position * h,
            10 * self._std_weight_velocity * h,
            10 * self._std_weight_velocity * h,
            1e-5,
            10 * self._std_weight_velocity * h,
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Propagates state and uncertainty one frame forward."""
        h = max(float(mean[3]), 1.0)
        std_pos = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-2,
            self._std_weight_position * h,
        ]
        std_vel = [
            self._std_weight_velocity * h,
            self._std_weight_velocity * h,
            1e-5,
            self._std_weight_velocity * h,
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        next_mean = self._motion_mat @ mean
        next_cov = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        return next_mean, next_cov

    def update(self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Runs Kalman measurement correction step."""
        h = max(float(mean[3]), 1.0)
        std = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-1,
            self._std_weight_position * h,
        ]
        innovation_cov = np.diag(np.square(std))
        projected_mean = self._update_mat @ mean
        projected_cov = self._update_mat @ covariance @ self._update_mat.T + innovation_cov

        kalman_gain = np.linalg.solve(projected_cov.T, (covariance @ self._update_mat.T).T).T
        innovation = measurement.astype(np.float64) - projected_mean
        new_mean = mean + kalman_gain @ innovation
        new_cov = covariance - kalman_gain @ projected_cov @ kalman_gain.T
        return new_mean, new_cov


def _xyxy_to_xyah(xyxy: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
    w = max(x2 - x1, 1.0)
    h = max(y2 - y1, 1.0)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return np.array([cx, cy, w / h, h], dtype=np.float64)


def _xyah_to_xyxy(xyah: np.ndarray) -> np.ndarray:
    cx, cy, aspect, h = float(xyah[0]), float(xyah[1]), float(xyah[2]), float(xyah[3])
    h = max(h, 1.0)
    w = max(aspect * h, 1.0)
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float64)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Computes pairwise IoU matrix of shape (N, M) between two (xyxy) box arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = boxes_a[:, None, :]
    b = boxes_b[None, :, :]
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)

    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])
    union = np.maximum(area_a + area_b - inter, 1e-9)
    return inter / union


def _linear_match(
    cost_matrix: np.ndarray,
    thresh: float,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Assigns tracks to detections below cost `thresh` using Jonker-Volgenant."""
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    clipped = np.minimum(cost_matrix.astype(np.float64), thresh + 1.0)
    row_ind, col_ind = linear_sum_assignment(clipped)

    matches: List[Tuple[int, int]] = []
    matched_rows = set()
    matched_cols = set()
    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        if cost_matrix[r, c] <= thresh:
            matches.append((r, c))
            matched_rows.add(r)
            matched_cols.add(c)

    unmatched_rows = [r for r in range(n_rows) if r not in matched_rows]
    unmatched_cols = [c for c in range(n_cols) if c not in matched_cols]
    return matches, unmatched_rows, unmatched_cols


@dataclass
class Tracklet:
    """Single tracked object state and cumulative lifecycle statistics."""

    track_id: int
    class_id: int
    class_name: str
    mean: np.ndarray
    covariance: np.ndarray
    score: float
    last_xyxy: np.ndarray
    state: str
    first_frame: int
    last_frame: int
    first_timestamp_s: float
    last_timestamp_s: float
    frames_observed: int
    confidences: List[float]
    size_categories: List[str]

    @property
    def predicted_xyxy(self) -> np.ndarray:
        """Current Kalman-predicted bounding box in (x1, y1, x2, y2)."""
        return _xyah_to_xyxy(self.mean[:4])

    def to_statistics_dict(self, fps: float) -> Dict[str, Any]:
        """Serializes per-track statistics cleanly for reports and API responses."""
        safe_fps = fps if fps > 0 else 30.0
        duration_frames = max(1, (self.last_frame - self.first_frame) + 1)
        dominant_size = Counter(self.size_categories).most_common(1)[0][0] if self.size_categories else "medium"
        avg_conf = sum(self.confidences) / len(self.confidences) if self.confidences else self.score
        max_conf = max(self.confidences) if self.confidences else self.score
        return {
            "track_id": int(self.track_id),
            "class_id": int(self.class_id),
            "class_name": self.class_name,
            "size_category": dominant_size,
            "first_frame": int(self.first_frame),
            "last_frame": int(self.last_frame),
            "frames_observed": int(self.frames_observed),
            "average_confidence": float(round(avg_conf, 4)),
            "max_confidence": float(round(max_conf, 4)),
            "duration_s": float(round(duration_frames / safe_fps, 2)),
            "first_timestamp_s": float(round(self.first_timestamp_s, 3)),
            "last_timestamp_s": float(round(self.last_timestamp_s, 3)),
        }


class PlasticByteTracker:
    """Session-isolated two-stage ByteTrack tracker for aquatic plastic videos."""

    def __init__(
        self,
        config: Optional[TrackerConfig] = None,
        config_path: Optional[Union[str, Path]] = None,
        min_confidence: Optional[float] = None,
        frame_width: int = 640,
        frame_height: int = 480,
    ) -> None:
        self.config = config.validate() if config is not None else load_tracker_config(config_path)
        self.frame_width = max(int(frame_width), 1)
        self.frame_height = max(int(frame_height), 1)
        self.kalman = KalmanFilterXYAH()

        # Align high/new track thresholds cleanly when a caller sets a lower detector threshold
        if min_confidence is not None and 0.0 < float(min_confidence) < self.config.track_high_thresh:
            self.effective_high_thresh = float(min_confidence)
            self.effective_new_thresh = float(min_confidence)
        else:
            self.effective_high_thresh = self.config.track_high_thresh
            self.effective_new_thresh = self.config.new_track_thresh

        self.reset()

    def reset(self) -> None:
        """Resets all tracks and restarts session track IDs cleanly from 1."""
        self._next_track_id = 0
        self.tracked_tracks: List[Tracklet] = []
        self.lost_tracks: List[Tracklet] = []
        self.removed_tracks: List[Tracklet] = []
        self.frame_observations: List[Dict[str, Any]] = []
        self.frame_timeline: List[Dict[str, Any]] = []
        self.size_counts: Dict[str, int] = {"small": 0, "medium": 0, "large": 0}
        self.total_frame_detections: int = 0
        self.peak_concurrent_tracks: int = 0
        self.last_active_tracks: int = 0

    def _allocate_id(self) -> int:
        self._next_track_id += 1
        return self._next_track_id

    def _normalize_detection(self, det: Dict[str, Any]) -> Dict[str, Any]:
        x1, y1, x2, y2 = float(det["x1"]), float(det["y1"]), float(det["x2"]), float(det["y2"])
        frame_area = float(self.frame_width * self.frame_height)
        bbox_area = det.get("bbox_area")
        if bbox_area is None:
            bbox_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        rel_area = det.get("relative_area")
        if rel_area is None:
            rel_area = float(bbox_area) / frame_area if frame_area > 0 else 0.0
        size_cat = det.get("size_category") or compute_size_category(float(rel_area))
        return {
            "class_id": int(det.get("class_id", 0)),
            "class_name": str(det.get("class_name", "plastic")),
            "confidence": float(det["confidence"]),
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "bbox_area": float(round(float(bbox_area), 2)),
            "relative_area": float(round(float(rel_area), 6)),
            "size_category": str(size_cat),
        }

    def _predict_pool(self, tracks: List[Tracklet]) -> None:
        for trk in tracks:
            mean = trk.mean.copy()
            if trk.state != "tracked":
                mean[7] = 0.0
            trk.mean, trk.covariance = self.kalman.predict(mean, trk.covariance)

    def _apply_match(
        self,
        trk: Tracklet,
        det: Dict[str, Any],
        frame_number: int,
        timestamp_s: float,
    ) -> Dict[str, Any]:
        xyxy = np.array([det["x1"], det["y1"], det["x2"], det["y2"]], dtype=np.float64)
        trk.mean, trk.covariance = self.kalman.update(trk.mean, trk.covariance, _xyxy_to_xyah(xyxy))
        trk.last_xyxy = xyxy
        trk.score = det["confidence"]
        trk.class_id = det["class_id"]
        trk.class_name = det["class_name"]
        trk.state = "tracked"
        trk.last_frame = frame_number
        trk.last_timestamp_s = timestamp_s
        trk.frames_observed += 1
        trk.confidences.append(det["confidence"])
        trk.size_categories.append(det["size_category"])
        return {
            **det,
            "track_id": int(trk.track_id),
            "frame_number": int(frame_number),
            "timestamp_s": float(round(timestamp_s, 3)),
        }

    def update(
        self,
        detections: List[Dict[str, Any]],
        frame_number: int,
        timestamp_s: Optional[float] = None,
        fps: float = 30.0,
    ) -> List[Dict[str, Any]]:
        """Updates tracker state for one frame and returns tracked detection records."""
        ts = float(timestamp_s) if timestamp_s is not None else (max(frame_number - 1, 0) / (fps if fps > 0 else 30.0))
        norm_dets = [self._normalize_detection(d) for d in detections]

        # Record frame-level size stats across all valid detections returned by YOLO
        for det in norm_dets:
            self.total_frame_detections += 1
            cat = det["size_category"]
            if cat in self.size_counts:
                self.size_counts[cat] += 1

        high_dets: List[Dict[str, Any]] = []
        low_dets: List[Dict[str, Any]] = []
        for det in norm_dets:
            if det["confidence"] >= self.effective_high_thresh:
                high_dets.append(det)
            elif det["confidence"] >= self.config.track_low_thresh:
                low_dets.append(det)

        track_pool = self.tracked_tracks + self.lost_tracks
        self._predict_pool(track_pool)

        # Stage 1: match tracked + lost pool with high-confidence detections
        if track_pool and high_dets:
            trk_boxes = np.asarray([t.predicted_xyxy for t in track_pool], dtype=np.float64)
            det_boxes = np.asarray([[d["x1"], d["y1"], d["x2"], d["y2"]] for d in high_dets], dtype=np.float64)
            ious = compute_iou_matrix(trk_boxes, det_boxes)
            if self.config.fuse_score:
                scores = np.asarray([d["confidence"] for d in high_dets], dtype=np.float64)[None, :]
                cost_matrix = 1.0 - (ious * scores)
            else:
                cost_matrix = 1.0 - ious
            matches1, unmatched_pool_idx, unmatched_high_idx = _linear_match(cost_matrix, self.config.match_thresh)
        else:
            matches1 = []
            unmatched_pool_idx = list(range(len(track_pool)))
            unmatched_high_idx = list(range(len(high_dets)))

        frame_outputs: List[Dict[str, Any]] = []
        next_tracked: List[Tracklet] = []
        next_lost: List[Tracklet] = []

        for t_idx, d_idx in matches1:
            trk = track_pool[t_idx]
            frame_outputs.append(self._apply_match(trk, high_dets[d_idx], frame_number, ts))
            next_tracked.append(trk)

        # Stage 2: match remaining previously-tracked objects against low-confidence detections
        rem_tracked: List[Tracklet] = []
        for t_idx in unmatched_pool_idx:
            trk = track_pool[t_idx]
            if trk.state == "tracked":
                rem_tracked.append(trk)
            else:
                # Lost tracks remain in lost pool until expiry
                next_lost.append(trk)

        if rem_tracked and low_dets:
            trk_boxes2 = np.asarray([t.predicted_xyxy for t in rem_tracked], dtype=np.float64)
            det_boxes2 = np.asarray([[d["x1"], d["y1"], d["x2"], d["y2"]] for d in low_dets], dtype=np.float64)
            cost_matrix2 = 1.0 - compute_iou_matrix(trk_boxes2, det_boxes2)
            matches2, unmatched_trk2, _ = _linear_match(cost_matrix2, 0.5)
        else:
            matches2 = []
            unmatched_trk2 = list(range(len(rem_tracked)))

        for t_idx, d_idx in matches2:
            trk = rem_tracked[t_idx]
            frame_outputs.append(self._apply_match(trk, low_dets[d_idx], frame_number, ts))
            next_tracked.append(trk)

        for t_idx in unmatched_trk2:
            trk = rem_tracked[t_idx]
            trk.state = "lost"
            next_lost.append(trk)

        # Prune lost tracks whose occlusion buffer expired
        surviving_lost: List[Tracklet] = []
        for trk in next_lost:
            if (frame_number - trk.last_frame) > self.config.track_buffer:
                trk.state = "removed"
                self.removed_tracks.append(trk)
            else:
                surviving_lost.append(trk)

        # Spawn new tracks from remaining high-confidence detections
        for d_idx in unmatched_high_idx:
            det = high_dets[d_idx]
            if det["confidence"] < self.effective_new_thresh:
                continue
            xyxy = np.array([det["x1"], det["y1"], det["x2"], det["y2"]], dtype=np.float64)
            mean, cov = self.kalman.initiate(_xyxy_to_xyah(xyxy))
            tid = self._allocate_id()
            new_trk = Tracklet(
                track_id=tid,
                class_id=det["class_id"],
                class_name=det["class_name"],
                mean=mean,
                covariance=cov,
                score=det["confidence"],
                last_xyxy=xyxy,
                state="tracked",
                first_frame=frame_number,
                last_frame=frame_number,
                first_timestamp_s=ts,
                last_timestamp_s=ts,
                frames_observed=1,
                confidences=[det["confidence"]],
                size_categories=[det["size_category"]],
            )
            next_tracked.append(new_trk)
            frame_outputs.append(
                {
                    **det,
                    "track_id": tid,
                    "frame_number": int(frame_number),
                    "timestamp_s": float(round(ts, 3)),
                }
            )

        self.tracked_tracks = next_tracked
        self.lost_tracks = surviving_lost
        self.last_active_tracks = len(next_tracked)
        self.peak_concurrent_tracks = max(self.peak_concurrent_tracks, self.last_active_tracks)

        frame_outputs.sort(key=lambda item: item["track_id"])
        self.frame_observations.extend(frame_outputs)
        self.frame_timeline.append(
            {
                "frame": int(frame_number),
                "timestamp_s": float(round(ts, 3)),
                "detections": len(norm_dets),
                "active_tracks": int(self.last_active_tracks),
            }
        )
        return frame_outputs

    def get_summary(self, frames_processed: int, fps: float) -> Dict[str, Any]:
        """Compiles final video tracking summary and per-track lifecycle table."""
        all_tracks = sorted(
            self.tracked_tracks + self.lost_tracks + self.removed_tracks,
            key=lambda t: t.track_id,
        )
        safe_fps = fps if fps > 0 else 30.0
        track_stats = [t.to_statistics_dict(safe_fps) for t in all_tracks]
        avg_duration = (
            round(sum(t["duration_s"] for t in track_stats) / len(track_stats), 2)
            if track_stats
            else 0.0
        )

        unique_size_counts: Dict[str, int] = {"small": 0, "medium": 0, "large": 0}
        for t in track_stats:
            cat = t["size_category"]
            if cat in unique_size_counts:
                unique_size_counts[cat] += 1

        return {
            "tracking_enabled": True,
            "tracker_name": self.config.tracker_type,
            "total_unique_objects": len(track_stats),
            "total_frame_detections": int(self.total_frame_detections),
            "active_tracks": int(self.last_active_tracks),
            "peak_concurrent_tracks": int(self.peak_concurrent_tracks),
            "average_track_duration_s": float(avg_duration),
            "size_distribution": dict(self.size_counts),
            "unique_size_distribution": unique_size_counts,
            "track_statistics": track_stats,
            "frame_timeline": list(self.frame_timeline),
            "frames_evaluated": int(frames_processed),
        }
