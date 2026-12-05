"""AquaGuard AI - Phase 4: Threshold Calibration, Image & Video Benchmark Suite.

Compares the Original Baseline checkpoint and Experiment B (stopped at Epoch 17) under
strictly identical CPU inference conditions across:
1. Validation-set confidence threshold calibration (0.25, 0.35, 0.40, 0.45, 0.49)
2. Multi-image direct inference comparison (boxes, confidences, size categories, schema)
3. End-to-end video processing comparison (FPS, detections, memory, output integrity, errors)
"""

import json
import logging
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List

import cv2

from ml_pipeline.config import configure_environment, resolve_model_checkpoint
from ml_pipeline.inference import PlasticDetector
from ml_pipeline.preprocessing import extract_image_metadata
from ml_pipeline.video_inference import process_video

configure_environment()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

THRESHOLDS = [0.25, 0.35, 0.40, 0.45, 0.49]


def _iou_xyxy(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0.0 else 0.0


def _score_predictions(
    cached_images: List[Dict[str, Any]],
    threshold: float,
    match_iou: float = 0.50,
) -> Dict[str, Any]:
    tp = 0
    fp = 0
    fn = 0
    missed_by_size = {"small": 0, "medium": 0, "large": 0}
    total_gt = 0

    for item in cached_images:
        gt_boxes = [dict(g, matched=False) for g in item["gt"]]
        total_gt += len(gt_boxes)
        preds = sorted(
            [p for p in item["preds"] if p["confidence"] >= threshold],
            key=lambda x: x["confidence"],
            reverse=True,
        )

        for p in preds:
            pbox = [p["x1"], p["y1"], p["x2"], p["y2"]]
            best_iou, best_idx = 0.0, -1
            for idx, gt in enumerate(gt_boxes):
                if gt["matched"]:
                    continue
                iou_val = _iou_xyxy(pbox, gt["box"])
                if iou_val >= match_iou and iou_val > best_iou:
                    best_iou, best_idx = iou_val, idx
            if best_idx >= 0:
                gt_boxes[best_idx]["matched"] = True
                tp += 1
            else:
                fp += 1

        for gt in gt_boxes:
            if not gt["matched"]:
                fn += 1
                missed_by_size[gt["size"]] += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / total_gt if total_gt > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "confidence": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "missed": fn,
        "total_gt": total_gt,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "missed_by_size": missed_by_size,
    }


def calibrate_thresholds(
    weights_path: Path,
    val_img_dir: Path,
    val_lbl_dir: Path,
    thresholds: List[float],
    nms_iou: float = 0.45,
) -> List[Dict[str, Any]]:
    """Collects predictions once at min threshold and scores across target thresholds."""
    min_conf = min(thresholds)
    detector = PlasticDetector(weights_path, confidence=min_conf, iou=nms_iou, device="cpu")
    cached_images: List[Dict[str, Any]] = []

    for img_p in sorted(val_img_dir.glob("*.jpg")):
        lbl_p = val_lbl_dir / f"{img_p.stem}.txt"
        res = detector.predict(img_p)
        W, H = res["image_width"], res["image_height"]
        gt_boxes = []
        if lbl_p.exists():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                _, cx, cy, bw, bh = map(float, line.split())
                x1, y1 = (cx - bw / 2.0) * W, (cy - bh / 2.0) * H
                x2, y2 = (cx + bw / 2.0) * W, (cy + bh / 2.0) * H
                area = bw * bh
                sz = "small" if area < 0.01 else ("medium" if area <= 0.05 else "large")
                gt_boxes.append({"box": [x1, y1, x2, y2], "size": sz})
        cached_images.append({"name": img_p.name, "gt": gt_boxes, "preds": res["detections"]})

    return [_score_predictions(cached_images, t) for t in thresholds]


def compare_sample_images(
    baseline_path: Path,
    exp_b_path: Path,
    image_paths: List[Path],
    out_dir: Path,
    confidence: float = 0.25,
    nms_iou: float = 0.45,
) -> Dict[str, Any]:
    """Compares both models on identical images using PlasticDetector."""
    out_dir.mkdir(parents=True, exist_ok=True)
    det_base = PlasticDetector(baseline_path, confidence=confidence, iou=nms_iou, device="cpu")
    det_expb = PlasticDetector(exp_b_path, confidence=confidence, iou=nms_iou, device="cpu")

    # Verify threshold filtering parity vs direct YOLO confidence=0.40 on first image
    det_base_040 = PlasticDetector(baseline_path, confidence=0.40, iou=nms_iou, device="cpu")
    res_025_filtered = [d for d in det_base.predict(image_paths[0])["detections"] if d["confidence"] >= 0.40]
    res_040_direct = det_base_040.predict(image_paths[0])["detections"]
    parity_ok = len(res_025_filtered) == len(res_040_direct) and all(
        abs(a["confidence"] - b["confidence"]) < 1e-4
        for a, b in zip(res_025_filtered, res_040_direct)
    )

    comparisons: List[Dict[str, Any]] = []
    expected_top_keys = {"image_width", "image_height", "detection_count", "detections", "inference_time_ms"}
    expected_det_keys = {"class_id", "class_name", "confidence", "x1", "y1", "x2", "y2", "bbox_area", "relative_area", "size_category"}

    for img_p in image_paths:
        meta = extract_image_metadata(img_p)
        base_out = out_dir / f"baseline_{img_p.stem}.jpg"
        expb_out = out_dir / f"expB_{img_p.stem}.jpg"

        res_base = det_base.annotate(img_p, output_path=base_out)
        res_expb = det_expb.annotate(img_p, output_path=expb_out)

        schema_compatible = (
            set(res_base.keys()) == set(res_expb.keys())
            and expected_top_keys.issubset(res_base.keys())
            and all(expected_det_keys.issubset(d.keys()) for d in res_base["detections"])
            and all(expected_det_keys.issubset(d.keys()) for d in res_expb["detections"])
        )

        comparisons.append({
            "image": img_p.name,
            "path": str(img_p).replace("\\", "/"),
            "preprocessing_metadata": meta,
            "schema_compatible": schema_compatible,
            "baseline": {
                "detection_count": res_base["detection_count"],
                "inference_time_ms": res_base["inference_time_ms"],
                "detections": res_base["detections"],
                "annotated_output": str(base_out).replace("\\", "/"),
            },
            "experiment_b": {
                "detection_count": res_expb["detection_count"],
                "inference_time_ms": res_expb["inference_time_ms"],
                "detections": res_expb["detections"],
                "annotated_output": str(expb_out).replace("\\", "/"),
            },
        })

    return {
        "threshold_filter_parity_verified": parity_ok,
        "confidence": confidence,
        "nms_iou": nms_iou,
        "images": comparisons,
    }


def _get_rss_mb() -> float:
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        return -1.0


def _verify_video_file(video_path: Path) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"readable": False, "frames": 0, "width": 0, "height": 0, "fps": 0.0}
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = round(float(cap.get(cv2.CAP_PROP_FPS)), 2)
    ok, _ = cap.read()
    cap.release()
    return {
        "readable": ok,
        "frames": frames,
        "width": w,
        "height": h,
        "fps": fps,
        "size_bytes": video_path.stat().st_size,
    }


def compare_videos(
    baseline_path: Path,
    exp_b_path: Path,
    source_video: Path,
    pred_dir: Path,
    confidence: float = 0.25,
    nms_iou: float = 0.45,
) -> Dict[str, Any]:
    """Benchmarks both checkpoints on identical video inputs including memory and error checks."""
    pred_dir.mkdir(parents=True, exist_ok=True)
    base_out = pred_dir / "phase4_baseline_video.mp4"
    expb_out = pred_dir / "phase4_experiment_b_video.mp4"

    results: Dict[str, Any] = {"source_video": str(source_video).replace("\\", "/"), "confidence": confidence, "nms_iou": nms_iou}

    for label, wpath, out_p in [
        ("baseline", baseline_path, base_out),
        ("experiment_b", exp_b_path, expb_out),
    ]:
        rss_before = _get_rss_mb()
        tracemalloc.start()
        t0 = time.perf_counter()
        metrics = process_video(
            model_path=str(wpath),
            source_path=str(source_video),
            output_path=str(out_p),
            confidence=confidence,
            iou=nms_iou,
            device="cpu",
        )
        wall_s = round(time.perf_counter() - t0, 3)
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rss_after = _get_rss_mb()

        video_check = _verify_video_file(out_p)
        results[label] = {
            "metrics": metrics,
            "wall_time_s": wall_s,
            "tracemalloc_peak_mb": round(peak_mem / (1024.0 * 1024.0), 2),
            "rss_before_mb": rss_before,
            "rss_after_mb": rss_after,
            "output_video": str(out_p).replace("\\", "/"),
            "output_integrity": video_check,
        }

    # Verify video error handling
    try:
        process_video(str(baseline_path), "nonexistent_video_file.mp4", str(pred_dir / "bad.mp4"))
        err_handled = False
    except FileNotFoundError:
        err_handled = True

    results["missing_video_raises_file_not_found"] = err_handled
    return results


def main() -> None:
    root = Path(".")
    baseline_path, _ = resolve_model_checkpoint("baseline", verify_load=True)
    exp_b_path, _ = resolve_model_checkpoint("experiment_b", verify_load=True)

    val_img_dir = root / "artifacts" / "yolo_dataset" / "images" / "val"
    val_lbl_dir = root / "artifacts" / "yolo_dataset" / "labels" / "val"

    logger.info("Running threshold calibration for Baseline...")
    calib_base = calibrate_thresholds(baseline_path, val_img_dir, val_lbl_dir, THRESHOLDS, nms_iou=0.45)

    logger.info("Running threshold calibration for Experiment B...")
    calib_expb = calibrate_thresholds(exp_b_path, val_img_dir, val_lbl_dir, THRESHOLDS, nms_iou=0.45)

    all_val_imgs = sorted(val_img_dir.glob("*.jpg"))
    sample_imgs = []
    unseen_img = root / "artifacts" / "sample_data" / "new_test.jpg"
    if unseen_img.exists():
        sample_imgs.append(unseen_img)
    for idx in [0, 15, 60, 180]:
        if idx < len(all_val_imgs):
            sample_imgs.append(all_val_imgs[idx])

    logger.info(f"Running image comparison on {len(sample_imgs)} identical images...")
    img_comp = compare_sample_images(
        baseline_path,
        exp_b_path,
        sample_imgs,
        root / "artifacts" / "evaluation" / "phase4_image_comparison",
        confidence=0.25,
        nms_iou=0.45,
    )

    source_video = root / "artifacts" / "sample_data" / "synthetic_test.mp4"
    logger.info(f"Running video comparison on {source_video}...")
    vid_comp = compare_videos(
        baseline_path,
        exp_b_path,
        source_video,
        root / "artifacts" / "predictions",
        confidence=0.25,
        nms_iou=0.45,
    )

    summary = {
        "calibration_disclaimer": (
            "Threshold sweeps are evaluated on the TrashCan 341-image validation set for operating-point "
            "calibration only, not independent generalization proof (38/41 val video IDs overlap train)."
        ),
        "threshold_calibration": {
            "nms_iou": 0.45,
            "match_iou": 0.50,
            "baseline": calib_base,
            "experiment_b": calib_expb,
        },
        "image_comparison": img_comp,
        "video_comparison": vid_comp,
    }

    out_json = root / "artifacts" / "evaluation" / "phase4_benchmark.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(f"Phase 4 benchmark saved to {out_json}")
    print(json.dumps(summary["threshold_calibration"], indent=2))
    print(json.dumps(summary["video_comparison"], indent=2))


if __name__ == "__main__":
    main()
