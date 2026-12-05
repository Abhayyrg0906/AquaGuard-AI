"""AquaGuard AI - Phase 3: Controlled Baseline vs Experiment B Evaluation & Error Comparison.

Evaluates two trained YOLO checkpoints under strictly identical validation settings
(dataset, imgsz, rect mode, NMS IoU, confidence), generates Ultralytics curves
(confusion matrix, PR curve, F1 curve), and compares missed detections and false
positives across all 341 validation images.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import cv2

from ml_pipeline.config import configure_environment
from ml_pipeline.inference import PlasticDetector
from ml_pipeline.train import extract_metrics

configure_environment()

from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _iou_xyxy(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0.0 else 0.0


def evaluate_checkpoint(
    weights_path: Path,
    data_yaml: Path,
    out_dir: Path,
    imgsz: int = 640,
    rect: bool = True,
    iou: float = 0.7,
) -> Dict[str, Any]:
    """Runs identical Ultralytics `.val()` evaluation and saves curves & confusion matrices."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights_path))
    val_res = model.val(
        data=str(data_yaml),
        imgsz=imgsz,
        rect=rect,
        iou=iou,
        device="cpu",
        plots=True,
        project=str(out_dir.parent.resolve()),
        name=out_dir.name,
        exist_ok=True,
        verbose=False,
    )
    metrics = extract_metrics(val_res)
    return {k: round(v, 4) for k, v in metrics.items()}


def analyze_errors(
    weights_path: Path,
    val_img_dir: Path,
    val_lbl_dir: Path,
    confidence: float = 0.25,
    nms_iou: float = 0.45,
    match_iou: float = 0.50,
) -> Dict[str, Any]:
    """Counts TP, FP, missed objects by size, and low-confidence detections across val split."""
    detector = PlasticDetector(weights_path, confidence=confidence, iou=nms_iou, device="cpu")

    tp_count = 0
    fp_count = 0
    missed_by_size = {"small": 0, "medium": 0, "large": 0}
    low_conf_count = 0
    per_image_missed: Dict[str, int] = {}
    per_image_fp: Dict[str, int] = {}

    for img_p in sorted(val_img_dir.glob("*.jpg")):
        lbl_p = val_lbl_dir / f"{img_p.stem}.txt"
        res = detector.predict(img_p)
        W, H = res["image_width"], res["image_height"]
        preds = res["detections"]

        gt_boxes = []
        for line in lbl_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            _, cx, cy, bw, bh = map(float, line.split())
            x1, y1 = (cx - bw / 2.0) * W, (cy - bh / 2.0) * H
            x2, y2 = (cx + bw / 2.0) * W, (cy + bh / 2.0) * H
            area = bw * bh
            sz = "small" if area < 0.01 else ("medium" if area <= 0.05 else "large")
            gt_boxes.append({"box": [x1, y1, x2, y2], "size": sz, "matched": False})

        img_fp = 0
        for p in preds:
            if p["confidence"] < 0.40:
                low_conf_count += 1
            pb = [p["x1"], p["y1"], p["x2"], p["y2"]]
            best_iou, best_gi = 0.0, -1
            for gi, g in enumerate(gt_boxes):
                if g["matched"]:
                    continue
                val = _iou_xyxy(pb, g["box"])
                if val > best_iou:
                    best_iou, best_gi = val, gi
            if best_iou >= match_iou and best_gi >= 0:
                gt_boxes[best_gi]["matched"] = True
                tp_count += 1
            else:
                fp_count += 1
                img_fp += 1

        img_fn = 0
        for g in gt_boxes:
            if not g["matched"]:
                missed_by_size[g["size"]] += 1
                img_fn += 1

        per_image_missed[img_p.name] = img_fn
        per_image_fp[img_p.name] = img_fp

    total_missed = sum(missed_by_size.values())
    return {
        "confidence_threshold": confidence,
        "nms_iou_threshold": nms_iou,
        "match_iou_threshold": match_iou,
        "true_positives": tp_count,
        "false_positives": fp_count,
        "total_missed_fn": total_missed,
        "missed_by_size": missed_by_size,
        "low_confidence_detections_lt_0_40": low_conf_count,
        "per_image_missed": per_image_missed,
        "per_image_fp": per_image_fp,
    }


def main() -> None:
    baseline_pt = Path("artifacts/training/baseline-10ep/weights/best.pt")
    exp_b_pt = Path("artifacts/training/experiments/experiment-B-30ep/weights/best.pt")
    data_yaml = Path("artifacts/yolo_dataset/dataset.yaml")
    val_img_dir = Path("artifacts/yolo_dataset/images/val")
    val_lbl_dir = Path("artifacts/yolo_dataset/labels/val")
    out_root = Path("artifacts/evaluation/phase3_comparison")
    out_root.mkdir(parents=True, exist_ok=True)

    logger.info("Evaluating Baseline (10ep) with rect=True (curves + standard val)...")
    base_rect_true = evaluate_checkpoint(
        baseline_pt, data_yaml, out_root / "baseline_10ep_rect", imgsz=640, rect=True, iou=0.7
    )
    logger.info("Evaluating Experiment B (30ep) with rect=True (curves + standard val)...")
    expb_rect_true = evaluate_checkpoint(
        exp_b_pt, data_yaml, out_root / "experiment_B_30ep_rect", imgsz=640, rect=True, iou=0.7
    )

    logger.info("Evaluating Baseline (10ep) with rect=False (square 640x640)...")
    base_rect_false = evaluate_checkpoint(
        baseline_pt, data_yaml, out_root / "baseline_10ep_square", imgsz=640, rect=False, iou=0.7
    )
    logger.info("Evaluating Experiment B (30ep) with rect=False (square 640x640)...")
    expb_rect_false = evaluate_checkpoint(
        exp_b_pt, data_yaml, out_root / "experiment_B_30ep_square", imgsz=640, rect=False, iou=0.7
    )

    logger.info("Evaluating Baseline vs Experiment B at identical conf=0.25, iou=0.45 (error analysis)...")
    base_err = analyze_errors(baseline_pt, val_img_dir, val_lbl_dir, confidence=0.25, nms_iou=0.45)
    expb_err = analyze_errors(exp_b_pt, val_img_dir, val_lbl_dir, confidence=0.25, nms_iou=0.45)

    # Identify top improved images (where Experiment B caught missed plastics)
    improved_images = sorted(
        [
            name
            for name in base_err["per_image_missed"]
            if expb_err["per_image_missed"][name] < base_err["per_image_missed"][name]
        ],
        key=lambda n: base_err["per_image_missed"][n] - expb_err["per_image_missed"][n],
        reverse=True,
    )
    regressed_images = sorted(
        [
            name
            for name in base_err["per_image_missed"]
            if expb_err["per_image_missed"][name] > base_err["per_image_missed"][name]
        ],
        key=lambda n: expb_err["per_image_missed"][n] - base_err["per_image_missed"][n],
        reverse=True,
    )

    # Save visual side-by-side examples for top 3 improved & top 3 still-missed
    err_vis_dir = out_root / "error_examples"
    err_vis_dir.mkdir(parents=True, exist_ok=True)
    det_base = PlasticDetector(baseline_pt, confidence=0.25, iou=0.45, device="cpu")
    det_expb = PlasticDetector(exp_b_pt, confidence=0.25, iou=0.45, device="cpu")
    saved_vis: List[str] = []
    for tag, names in [("improved", improved_images[:3]), ("regressed", regressed_images[:3])]:
        for img_name in names:
            img_p = val_img_dir / img_name
            b_img = cv2.imread(str(img_p))
            e_img = b_img.copy()
            H, W = b_img.shape[:2]
            for line in (val_lbl_dir / f"{Path(img_name).stem}.txt").read_text().splitlines():
                if not line.strip():
                    continue
                _, cx, cy, bw, bh = map(float, line.split())
                gbox = (int((cx - bw / 2) * W), int((cy - bh / 2) * H)), (int((cx + bw / 2) * W), int((cy + bh / 2) * H))
                cv2.rectangle(b_img, gbox[0], gbox[1], (0, 255, 0), 2)
                cv2.rectangle(e_img, gbox[0], gbox[1], (0, 255, 0), 2)
            for p in det_base.predict(img_p)["detections"]:
                cv2.rectangle(b_img, (int(p["x1"]), int(p["y1"])), (int(p["x2"]), int(p["y2"])), (0, 0, 255), 2)
            for p in det_expb.predict(img_p)["detections"]:
                cv2.rectangle(e_img, (int(p["x1"]), int(p["y1"])), (int(p["x2"]), int(p["y2"])), (255, 165, 0), 2)
            combined = cv2.hconcat([b_img, e_img])
            out_file = err_vis_dir / f"{tag}_{img_name}"
            cv2.imwrite(str(out_file), combined)
            saved_vis.append(str(out_file))

    summary = {
        "validation_rect_true": {
            "settings": {"imgsz": 640, "rect": True, "iou": 0.7, "device": "cpu"},
            "baseline_10ep": base_rect_true,
            "experiment_B_30ep": expb_rect_true,
            "delta": {k: round(expb_rect_true[k] - base_rect_true[k], 4) for k in base_rect_true},
        },
        "validation_rect_false": {
            "settings": {"imgsz": 640, "rect": False, "iou": 0.7, "device": "cpu"},
            "baseline_10ep": base_rect_false,
            "experiment_B_30ep": expb_rect_false,
            "delta": {k: round(expb_rect_false[k] - base_rect_false[k], 4) for k in base_rect_false},
        },
        "error_analysis_conf025_iou045": {
            "baseline_10ep": {k: v for k, v in base_err.items() if not k.startswith("per_image_")},
            "experiment_B_30ep": {k: v for k, v in expb_err.items() if not k.startswith("per_image_")},
            "improved_image_count": len(improved_images),
            "regressed_image_count": len(regressed_images),
            "improved_images_sample": improved_images[:10],
            "regressed_images_sample": regressed_images[:10],
            "saved_visual_comparisons": saved_vis,
        },
    }

    out_json = out_root / "comparison_summary.json"
    out_json.write_text(json.dumps(summary, indent=4), encoding="utf-8")
    logger.info(f"Comparison report written to {out_json}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
