"""AquaGuard AI - Phase 2: PyTorch vs ONNX Runtime Benchmark & Evaluation.

Measures model load time, warm-up-adjusted latency (mean, median, FPS), peak memory,
detection consistency across multiple images, full validation set accuracy metrics
(Precision, Recall, mAP@0.5, mAP@0.5:0.95), and video processing throughput.
"""

import json
import logging
import os
import statistics
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import psutil

from ml_pipeline.config import configure_environment
from ml_pipeline.inference import PlasticDetector
from ml_pipeline.onnx_inference import ONNXPlasticDetector, _letterbox_bgr, process_video_onnx
from ml_pipeline.train import extract_metrics
from ml_pipeline.video_inference import process_video

configure_environment()

from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _compute_iou(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def benchmark_image_inference(
    pt_path: Path,
    onnx_path: Path,
    image_paths: List[Path],
    warmup_iters: int = 5,
    conf: float = 0.25,
    iou: float = 0.45,
) -> Dict[str, Any]:
    """Benchmarks PyTorch CPU vs ONNX Runtime CPU on identical 640x640 letterboxed images."""
    proc = psutil.Process(os.getpid())

    # Preload identical 640x640 BGR letterboxed inputs in memory so disk I/O is excluded
    # and both runtimes receive identical (640, 640, 3) inputs.
    letterboxed_inputs: List[Tuple[str, np.ndarray]] = []
    for p in image_paths:
        raw_bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if raw_bgr is None:
            continue
        lb_bgr, _, _ = _letterbox_bgr(raw_bgr, new_shape=(640, 640))
        letterboxed_inputs.append((p.name, lb_bgr))

    # --- 1. PyTorch CPU Benchmark ---
    pt_rss_before_mb = proc.memory_info().rss / (1024 * 1024)
    tracemalloc.start()
    t0 = time.perf_counter()
    pt_detector = PlasticDetector(pt_path, confidence=conf, iou=iou, device="cpu")
    pt_load_ms = (time.perf_counter() - t0) * 1000.0

    # Warm-up iterations
    for i in range(warmup_iters):
        _, warm_img = letterboxed_inputs[i % len(letterboxed_inputs)]
        pt_detector.predict(warm_img)

    pt_latencies: List[float] = []
    pt_results: List[Dict[str, Any]] = []
    for name, img_bgr in letterboxed_inputs:
        t_start = time.perf_counter()
        res = pt_detector.predict(img_bgr)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        pt_latencies.append(elapsed_ms)
        res["source"] = name
        pt_results.append(res)

    _, pt_traced_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    pt_rss_after_mb = proc.memory_info().rss / (1024 * 1024)

    # --- 2. ONNX Runtime CPU Benchmark ---
    onnx_rss_before_mb = proc.memory_info().rss / (1024 * 1024)
    tracemalloc.start()
    t0 = time.perf_counter()
    onnx_detector = ONNXPlasticDetector(onnx_path, confidence=conf, iou=iou)
    onnx_load_ms = (time.perf_counter() - t0) * 1000.0

    # Warm-up iterations
    for i in range(warmup_iters):
        _, warm_img = letterboxed_inputs[i % len(letterboxed_inputs)]
        onnx_detector.predict(warm_img)

    onnx_latencies: List[float] = []
    onnx_results: List[Dict[str, Any]] = []
    for name, img_bgr in letterboxed_inputs:
        t_start = time.perf_counter()
        res = onnx_detector.predict(img_bgr)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        onnx_latencies.append(elapsed_ms)
        res["source"] = name
        onnx_results.append(res)

    _, onnx_traced_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    onnx_rss_after_mb = proc.memory_info().rss / (1024 * 1024)

    # --- 3. Consistency & Confidence Analysis ---
    pt_det_count = sum(r["detection_count"] for r in pt_results)
    onnx_det_count = sum(r["detection_count"] for r in onnx_results)

    pt_confs = [d["confidence"] for r in pt_results for d in r["detections"]]
    onnx_confs = [d["confidence"] for r in onnx_results for d in r["detections"]]

    exact_count_matches = 0
    matched_ious: List[float] = []
    conf_diffs: List[float] = []

    for r_pt, r_ox in zip(pt_results, onnx_results):
        if r_pt["detection_count"] == r_ox["detection_count"]:
            exact_count_matches += 1
        for d_pt in r_pt["detections"]:
            best_iou = 0.0
            best_conf_diff = None
            b_pt = [d_pt["x1"], d_pt["y1"], d_pt["x2"], d_pt["y2"]]
            for d_ox in r_ox["detections"]:
                b_ox = [d_ox["x1"], d_ox["y1"], d_ox["x2"], d_ox["y2"]]
                iou_val = _compute_iou(b_pt, b_ox)
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_conf_diff = abs(d_pt["confidence"] - d_ox["confidence"])
            if best_iou > 0.0:
                matched_ious.append(best_iou)
                if best_conf_diff is not None:
                    conf_diffs.append(best_conf_diff)

    def _summarize(latencies: List[float], load_ms: float, rss_delta: float, traced_peak: int, det_cnt: int, confs: List[float]) -> Dict[str, Any]:
        avg_ms = statistics.mean(latencies)
        med_ms = statistics.median(latencies)
        return {
            "model_load_time_ms": round(load_ms, 2),
            "images_tested": len(latencies),
            "avg_inference_latency_ms": round(avg_ms, 2),
            "median_inference_latency_ms": round(med_ms, 2),
            "min_inference_latency_ms": round(min(latencies), 2),
            "max_inference_latency_ms": round(max(latencies), 2),
            "fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0,
            "rss_delta_mb": round(rss_delta, 2),
            "python_traced_peak_mb": round(traced_peak / (1024 * 1024), 2),
            "total_detections": det_cnt,
            "avg_confidence": round(statistics.mean(confs), 4) if confs else 0.0,
        }

    return {
        "input_preprocessing": "Identical 640x640 letterboxed BGR images, warmup_iters=" + str(warmup_iters),
        "pytorch": _summarize(
            pt_latencies,
            pt_load_ms,
            pt_rss_after_mb - pt_rss_before_mb,
            pt_traced_peak_bytes,
            pt_det_count,
            pt_confs,
        ),
        "onnx": _summarize(
            onnx_latencies,
            onnx_load_ms,
            onnx_rss_after_mb - onnx_rss_before_mb,
            onnx_traced_peak_bytes,
            onnx_det_count,
            onnx_confs,
        ),
        "consistency": {
            "exact_count_match_images": exact_count_matches,
            "total_images": len(letterboxed_inputs),
            "count_agreement_rate": round(exact_count_matches / len(letterboxed_inputs), 4) if letterboxed_inputs else 0.0,
            "mean_matched_box_iou": round(statistics.mean(matched_ious), 4) if matched_ious else 0.0,
            "mean_abs_confidence_diff": round(statistics.mean(conf_diffs), 5) if conf_diffs else 0.0,
            "max_abs_confidence_diff": round(max(conf_diffs), 5) if conf_diffs else 0.0,
        },
    }


def evaluate_validation_accuracy(pt_path: Path, onnx_path: Path, data_yaml: Path) -> Dict[str, Any]:
    """Evaluates PyTorch vs ONNX models on the exact same validation dataset split."""
    logger.info("Running validation dataset evaluation for PyTorch model...")
    pt_model = YOLO(str(pt_path))
    pt_val = pt_model.val(data=str(data_yaml), imgsz=640, device="cpu", verbose=False, plots=False)
    pt_metrics = extract_metrics(pt_val)

    logger.info("Running validation dataset evaluation for ONNX model...")
    onnx_model = YOLO(str(onnx_path), task="detect")
    onnx_val = onnx_model.val(data=str(data_yaml), imgsz=640, device="cpu", verbose=False, plots=False)
    onnx_metrics = extract_metrics(onnx_val)

    return {
        "dataset_yaml": str(data_yaml),
        "pytorch": {k: round(v, 4) for k, v in pt_metrics.items()},
        "onnx": {k: round(v, 4) for k, v in onnx_metrics.items()},
        "delta_onnx_minus_pytorch": {
            k: round(onnx_metrics[k] - pt_metrics[k], 5) for k in pt_metrics
        },
    }


def benchmark_video(pt_path: Path, onnx_path: Path, video_path: Path) -> Dict[str, Any]:
    """Benchmarks PyTorch vs ONNX video inference on identical video file."""
    pt_out = Path("artifacts/predictions/benchmark_pytorch_video.mp4")
    onnx_out = Path("artifacts/predictions/benchmark_onnx_video.mp4")

    logger.info("Running PyTorch video benchmark...")
    pt_vid = process_video(
        model_path=str(pt_path),
        source_path=str(video_path),
        output_path=str(pt_out),
        confidence=0.25,
        iou=0.45,
        device="cpu",
    )

    logger.info("Running ONNX Runtime video benchmark...")
    onnx_vid = process_video_onnx(
        model_path=str(onnx_path),
        source_path=str(video_path),
        output_path=str(onnx_out),
        confidence=0.25,
        iou=0.45,
    )

    return {
        "source_video": str(video_path),
        "pytorch": pt_vid,
        "onnx": onnx_vid,
    }


def main() -> None:
    pt_path = Path("artifacts/training/baseline-10ep/weights/best.pt")
    onnx_path = Path("artifacts/training/onnx/best.onnx")
    data_yaml = Path("artifacts/yolo_dataset/dataset.yaml")
    video_path = Path("artifacts/sample_data/synthetic_test.mp4")

    val_imgs = sorted(Path("artifacts/yolo_dataset/images/val").glob("*.jpg"))[:24]
    test_images = [Path("artifacts/sample_data/new_test.jpg")] + val_imgs

    report = {
        "pytorch_model_size_bytes": pt_path.stat().st_size,
        "onnx_model_size_bytes": onnx_path.stat().st_size,
        "image_benchmark": benchmark_image_inference(pt_path, onnx_path, test_images, warmup_iters=5),
        "validation_accuracy": evaluate_validation_accuracy(pt_path, onnx_path, data_yaml),
        "video_benchmark": benchmark_video(pt_path, onnx_path, video_path),
    }

    out_json = Path("artifacts/evaluation/onnx_benchmark.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=4), encoding="utf-8")
    logger.info(f"Saved complete benchmark report to {out_json}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
