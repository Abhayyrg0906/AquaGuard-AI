"""Unit tests for ml_pipeline.performance (Module 4)."""

import pytest
from ml_pipeline.performance import PerformanceTracker, PerformanceRecord


def test_performance_tracker_empty():
    tracker = PerformanceTracker(device="CPU")
    summary = tracker.compute_summary()
    assert summary["total_inferences"] == 0
    assert summary["average_inference_time_ms"] == 0.0
    assert summary["equivalent_fps"] == 0.0
    assert summary["device"] == "CPU"
    assert summary["total_detections"] == 0


def test_performance_tracker_record_and_summary():
    tracker = PerformanceTracker(device="CPU")
    rec1 = tracker.record(
        source="img1.jpg",
        inference_time_ms=40.0,
        total_processing_time_ms=50.0,
        detection_count=2,
        resolution=(640, 640)
    )
    assert rec1.inference_time_ms == 40.0
    assert rec1.device == "CPU"

    rec2 = tracker.record(
        source="img2.jpg",
        inference_time_ms=60.0,
        total_processing_time_ms=70.0,
        detection_count=4,
        resolution=(640, 640)
    )

    summary = tracker.compute_summary()
    assert summary["total_inferences"] == 2
    assert summary["average_inference_time_ms"] == 50.0
    assert summary["average_processing_time_ms"] == 60.0
    # equivalent FPS = 1000 / 60.0 ~= 16.67
    assert 16.5 <= summary["equivalent_fps"] <= 16.8
    assert summary["total_detections"] == 6


def test_performance_tracker_clear():
    tracker = PerformanceTracker(device="CPU")
    tracker.record("img.jpg", 30.0, 40.0, 1, (640, 640))
    assert len(tracker.records) == 1
    tracker.clear()
    assert len(tracker.records) == 0
    assert tracker.compute_summary()["total_inferences"] == 0
