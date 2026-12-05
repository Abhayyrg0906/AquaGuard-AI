"""AquaGuard AI - Module 4: Performance Evaluation Utilities.

Provides lightweight utilities for recording, aggregating, and reporting
model execution metrics, latency, FPS throughput, and hardware configurations.
"""

import time
import logging
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class PerformanceRecord:
    """Stores a single inference execution timing record."""
    source: str
    inference_time_ms: float
    total_processing_time_ms: float
    detection_count: int
    resolution: Tuple[int, int]  # (width, height)
    device: str
    timestamp: float = field(default_factory=time.time)


class PerformanceTracker:
    """
    Lightweight runtime performance tracker for evaluating model throughput
    without repeated unnecessary benchmarking.
    """
    def __init__(self, device: str = "CPU"):
        self.device = device
        self.records: List[PerformanceRecord] = []

    def record(
        self,
        source: str,
        inference_time_ms: float,
        total_processing_time_ms: float,
        detection_count: int,
        resolution: Tuple[int, int]
    ) -> PerformanceRecord:
        """Adds a new timing record to the tracker."""
        rec = PerformanceRecord(
            source=source,
            inference_time_ms=inference_time_ms,
            total_processing_time_ms=total_processing_time_ms,
            detection_count=detection_count,
            resolution=resolution,
            device=self.device
        )
        self.records.append(rec)
        return rec

    def compute_summary(self) -> Dict[str, Any]:
        """Calculates aggregated performance summary metrics."""
        if not self.records:
            return {
                "total_inferences": 0,
                "average_inference_time_ms": 0.0,
                "average_processing_time_ms": 0.0,
                "equivalent_fps": 0.0,
                "device": self.device,
                "total_detections": 0
            }

        n = len(self.records)
        sum_inf = sum(r.inference_time_ms for r in self.records)
        sum_proc = sum(r.total_processing_time_ms for r in self.records)
        total_dets = sum(r.detection_count for r in self.records)

        avg_inf = sum_inf / n
        avg_proc = sum_proc / n
        equiv_fps = 1000.0 / avg_proc if avg_proc > 0 else 0.0

        return {
            "total_inferences": n,
            "average_inference_time_ms": float(round(avg_inf, 2)),
            "average_processing_time_ms": float(round(avg_proc, 2)),
            "equivalent_fps": float(round(equiv_fps, 2)),
            "device": self.device,
            "total_detections": total_dets
        }

    def clear(self) -> None:
        """Clears stored history."""
        self.records.clear()
