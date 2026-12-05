"""AquaGuard AI - Phase 1 (Grouped Training): Controlled Evaluation & Comparison.

Evaluates the newly trained grouped-split YOLOv8n model on the non-overlapping
grouped validation set (351 images, 374 GT boxes, 16 video IDs) alongside Existing
Baseline and Experiment B under identical validation protocols.

Explicitly marks Existing Baseline and Experiment B as non-independent references
because they were trained on the original split (artifacts/yolo_dataset/).
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2

from ml_pipeline.config import BASE_DIR, configure_environment, resolve_model_checkpoint
from ml_pipeline.inference import PlasticDetector
from ml_pipeline.phase3_compare import evaluate_checkpoint
from ml_pipeline.prepare_grouped_split import extract_video_id

configure_environment()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def analyze_grouped_errors(
    weights_path: Path,
    val_img_dir: Path,
    val_lbl_dir: Path,
    confidence: float = 0.25,
    nms_iou: float = 0.45,
    match_iou: float = 0.50,
) -> Dict[str, Any]:
    """Evaluates per-image predictions, TP/FP/FN, size breakdown, and CPU latency."""
    detector = PlasticDetector(weights_path, confidence=confidence, iou=nms_iou, device="cpu")

    tp_count = 0
    fp_count = 0
    fn_count = 0
    missed_by_size = {"small": 0, "medium": 0, "large": 0}
    gt_by_size = {"small": 0, "medium": 0, "large": 0}
    tp_by_size = {"small": 0, "medium": 0, "large": 0}
    per_image_records: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []

    val_imgs = sorted(val_img_dir.glob("*.jpg"))
    # Warmup once on first image so cold start doesn't skew latency average
    if val_imgs:
        detector.predict(val_imgs[0])

    for img_p in val_imgs:
        lbl_p = val_lbl_dir / f"{img_p.stem}.txt"
        t0 = time.perf_counter()
        res = detector.predict(img_p)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        W, H = res["image_width"], res["image_height"]
        preds = sorted(res["detections"], key=lambda x: x["confidence"], reverse=True)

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
                gt_by_size[sz] += 1
                gt_boxes.append({"box": [x1, y1, x2, y2], "size": sz, "matched": False})

        img_tp = 0
        img_fp = 0
        for p in preds:
            pbox = [p["x1"], p["y1"], p["x2"], p["y2"]]
            best_iou, best_idx = 0.0, -1
            for idx, gt in enumerate(gt_boxes):
                if gt["matched"]:
                    continue
                ix1, iy1 = max(pbox[0], gt["box"][0]), max(pbox[1], gt["box"][1])
                ix2, iy2 = min(pbox[2], gt["box"][2]), min(pbox[3], gt["box"][3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                ua = (
                    (pbox[2] - pbox[0]) * (pbox[3] - pbox[1])
                    + (gt["box"][2] - gt["box"][0]) * (gt["box"][3] - gt["box"][1])
                    - inter
                )
                val_iou = inter / ua if ua > 0.0 else 0.0
                if val_iou >= match_iou and val_iou > best_iou:
                    best_iou, best_idx = val_iou, idx
            if best_idx >= 0:
                gt_boxes[best_idx]["matched"] = True
                tp_count += 1
                img_tp += 1
                tp_by_size[gt_boxes[best_idx]["size"]] += 1
            else:
                fp_count += 1
                img_fp += 1

        img_fn = 0
        for gt in gt_boxes:
            if not gt["matched"]:
                fn_count += 1
                img_fn += 1
                missed_by_size[gt["size"]] += 1

        per_image_records.append({
            "image": img_p.name,
            "video_id": extract_video_id(img_p.name),
            "gt_count": len(gt_boxes),
            "pred_count": len(preds),
            "tp": img_tp,
            "fp": img_fp,
            "fn": img_fn,
            "predictions": preds,
        })

    avg_lat = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
    small_total = gt_by_size["small"]
    small_recall = round(tp_by_size["small"] / small_total, 4) if small_total > 0 else 0.0

    return {
        "confidence": confidence,
        "nms_iou": nms_iou,
        "match_iou": match_iou,
        "images_evaluated": len(val_imgs),
        "total_gt": sum(gt_by_size.values()),
        "tp": tp_count,
        "fp": fp_count,
        "fn": fn_count,
        "gt_by_size": gt_by_size,
        "tp_by_size": tp_by_size,
        "missed_by_size": missed_by_size,
        "small_object_recall": small_recall,
        "avg_inference_latency_ms_cpu": round(avg_lat, 2),
        "approx_image_fps_cpu": round(1000.0 / avg_lat, 2) if avg_lat > 0 else 0.0,
        "per_image_predictions": per_image_records,
    }


def _compute_original_train_leakage_into_grouped_val() -> Dict[str, Any]:
    """Counts how many grouped validation videos appeared in the original training split."""
    orig_train_dir = BASE_DIR / "artifacts" / "yolo_dataset" / "images" / "train"
    grp_val_dir = BASE_DIR / "artifacts" / "yolo_dataset_video_grouped" / "images" / "val"
    orig_train_vids = {extract_video_id(p.name) for p in orig_train_dir.glob("*.jpg")}
    grp_val_imgs = sorted(grp_val_dir.glob("*.jpg"))
    grp_val_vids = {extract_video_id(p.name) for p in grp_val_imgs}
    overlap_vids = sorted(orig_train_vids & grp_val_vids)
    overlap_imgs = sum(1 for p in grp_val_imgs if extract_video_id(p.name) in orig_train_vids)
    return {
        "grouped_val_total_videos": len(grp_val_vids),
        "grouped_val_total_images": len(grp_val_imgs),
        "videos_seen_by_original_train": len(overlap_vids),
        "images_seen_by_original_train": overlap_imgs,
        "overlapping_video_ids": overlap_vids,
    }


def main() -> None:
    grouped_yaml = BASE_DIR / "artifacts" / "yolo_dataset_video_grouped" / "dataset.yaml"
    val_img_dir = BASE_DIR / "artifacts" / "yolo_dataset_video_grouped" / "images" / "val"
    val_lbl_dir = BASE_DIR / "artifacts" / "yolo_dataset_video_grouped" / "labels" / "val"
    out_root = BASE_DIR / "artifacts" / "evaluation" / "grouped_split_comparison"
    out_root.mkdir(parents=True, exist_ok=True)

    baseline_path, _ = resolve_model_checkpoint("baseline", verify_load=True)
    exp_b_path, _ = resolve_model_checkpoint("experiment_b", verify_load=True)
    grouped_path = BASE_DIR / "artifacts" / "training" / "experiments" / "grouped-split-yolov8n" / "weights" / "best.pt"
    if not grouped_path.exists():
        raise FileNotFoundError(f"Grouped-split trained checkpoint not found at: {grouped_path}")

    leakage_ctx = _compute_original_train_leakage_into_grouped_val()
    models_to_eval = [
        ("baseline", baseline_path, "Original split (10 ep) - NOT independent on grouped val"),
        ("experiment_b", exp_b_path, "Original split (17/30 ep) - NOT independent on grouped val"),
        ("grouped_yolov8n", grouped_path, "Video-grouped split (10 ep) - Zero-leakage independent val"),
    ]

    summary: Dict[str, Any] = {
        "evaluation_protocol": {
            "dataset_yaml": str(grouped_yaml).replace("\\", "/"),
            "imgsz": 640,
            "rect": True,
            "val_iou": 0.7,
            "device": "cpu",
            "error_analysis_conf": 0.25,
            "error_analysis_nms_iou": 0.45,
            "error_analysis_match_iou": 0.50,
        },
        "provenance_disclosure": leakage_ctx,
        "models": {},
    }

    for key, wpath, provenance_note in models_to_eval:
        logger.info(f"Evaluating {key} ({wpath}) on grouped validation set...")
        val_metrics = evaluate_checkpoint(wpath, grouped_yaml, out_root / key, imgsz=640, rect=True, iou=0.7)
        err_stats = analyze_grouped_errors(wpath, val_img_dir, val_lbl_dir, confidence=0.25, nms_iou=0.45, match_iou=0.50)

        per_img_path = out_root / f"{key}_per_image_predictions.json"
        per_img_path.write_text(json.dumps(err_stats.pop("per_image_predictions"), indent=2), encoding="utf-8")

        summary["models"][key] = {
            "weights_path": str(wpath.relative_to(BASE_DIR)).replace("\\", "/"),
            "provenance_note": provenance_note,
            "independent_on_grouped_val": (key == "grouped_yolov8n"),
            "rect_val_metrics": val_metrics,
            "error_analysis": err_stats,
            "per_image_predictions_file": str(per_img_path.relative_to(BASE_DIR)).replace("\\", "/"),
            "plots_dir": str((out_root / key).relative_to(BASE_DIR)).replace("\\", "/"),
        }

    out_summary = out_root / "grouped_comparison_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(f"Grouped split comparison complete: {out_summary}")
    print(json.dumps({
        k: {
            "rect_val_metrics": v["rect_val_metrics"],
            "tp_fp_fn": [v["error_analysis"]["tp"], v["error_analysis"]["fp"], v["error_analysis"]["fn"]],
            "small_obj_recall": v["error_analysis"]["small_object_recall"],
            "avg_latency_ms": v["error_analysis"]["avg_inference_latency_ms_cpu"],
            "fps": v["error_analysis"]["approx_image_fps_cpu"],
        }
        for k, v in summary["models"].items()
    }, indent=2))


if __name__ == "__main__":
    main()
