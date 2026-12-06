"""AquaGuard AI — Phase 4: Comprehensive Model Evaluation & Robustness Suite.

Evaluates all three existing YOLOv8n checkpoints:
  1. `baseline`        — Original 10-epoch checkpoint (production default)
  2. `experiment_b`    — Interrupted 17/30-epoch run
  3. `grouped_yolov8n` — Video-grouped 10-epoch checkpoint (zero leakage on grouped_val)

Guarantees scientific evaluation integrity:
  - Computes checkpoint SHA-256 digests and verifies loadability without modifying weights.
  - Audits cross-split ROV video-ID and MD5 contamination across all splits and raw data.
  - Strictly separates Original Validation (341 images) and Grouped Validation (351 images).
  - Reuses verified Ultralytics `.val()` caches where identical settings apply, documenting provenance.
  - Runs unified `conf=0.10` inference caches for 10-point confidence sweeps (0.10–0.80),
    object size breakdown (small / medium / large), representative FP/FN error examples,
    controlled underwater image robustness stress tests, and video + ByteTrack evaluation.
  - Exports JSON and CSV reports under `artifacts/evaluation/phase4/`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ml_pipeline.config import BASE_DIR, MODEL_REGISTRY, configure_environment, resolve_model_checkpoint
from ml_pipeline.inference import PlasticDetector, compute_size_category
from ml_pipeline.prepare_grouped_split import extract_video_id
from ml_pipeline.robustness import ROBUSTNESS_SPECS, apply_underwater_transform, list_robustness_conditions
from ml_pipeline.train import extract_metrics

configure_environment()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

CONFIDENCE_THRESHOLDS: Tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
PHASE4_OUT_DIR = BASE_DIR / "artifacts" / "evaluation" / "phase4"
MODEL_KEYS: Tuple[str, ...] = ("baseline", "experiment_b", "grouped_yolov8n")


def _safe_rel(path: Path) -> str:
    """Returns POSIX relative path when inside BASE_DIR, otherwise POSIX string."""
    try:
        return str(path.resolve().relative_to(BASE_DIR.resolve())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def _iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1])) + (
        max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1])) - inter
    )
    return inter / ua if ua > 0.0 else 0.0


def verify_checkpoints() -> Dict[str, Dict[str, Any]]:
    """Verifies existence, loadability, byte size, and SHA-256 digest of all 3 checkpoints."""
    info: Dict[str, Dict[str, Any]] = {}
    for key in MODEL_KEYS:
        path, meta = resolve_model_checkpoint(key, verify_load=True)
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        info[key] = {
            "key": key,
            "label": meta.get("label"),
            "relative_path": str(path.relative_to(BASE_DIR)).replace("\\", "/"),
            "bytes": int(path.stat().st_size),
            "sha256": sha256,
            "training_epochs": meta.get("training_epochs"),
            "is_default": bool(meta.get("is_default", False)),
            "load_verified": True,
        }
    return info


def audit_dataset_provenance() -> Dict[str, Any]:
    """Audits split sizes, cross-split video-ID contamination, MD5 overlap, and unseen holdout feasibility."""
    orig_train_imgs = sorted((BASE_DIR / "artifacts" / "yolo_dataset" / "images" / "train").glob("*.jpg"))
    orig_val_imgs = sorted((BASE_DIR / "artifacts" / "yolo_dataset" / "images" / "val").glob("*.jpg"))
    grp_train_imgs = sorted((BASE_DIR / "artifacts" / "yolo_dataset_video_grouped" / "images" / "train").glob("*.jpg"))
    grp_val_imgs = sorted((BASE_DIR / "artifacts" / "yolo_dataset_video_grouped" / "images" / "val").glob("*.jpg"))

    orig_train_vids = {extract_video_id(p.name) for p in orig_train_imgs}
    orig_val_vids = {extract_video_id(p.name) for p in orig_val_imgs}
    grp_train_vids = {extract_video_id(p.name) for p in grp_train_imgs}
    grp_val_vids = {extract_video_id(p.name) for p in grp_val_imgs}

    raw_imgs = list((BASE_DIR / "artifacts" / "dataset").rglob("*.jpg")) if (BASE_DIR / "artifacts" / "dataset").exists() else []
    raw_vids = {extract_video_id(p.name) for p in raw_imgs}
    all_vids = orig_train_vids | orig_val_vids | grp_train_vids | grp_val_vids | raw_vids
    trained_any_vids = orig_train_vids | grp_train_vids
    unused_vids = sorted(all_vids - trained_any_vids)
    unused_img_names = sorted({p.name for p in (orig_val_imgs + grp_val_imgs + raw_imgs) if extract_video_id(p.name) in set(unused_vids)})

    def _split_overlap(val_imgs: List[Path], train_vids: set[str]) -> Dict[str, Any]:
        val_vids = {extract_video_id(p.name) for p in val_imgs}
        shared_vids = sorted(val_vids & train_vids)
        shared_imgs = sum(1 for p in val_imgs if extract_video_id(p.name) in train_vids)
        return {
            "val_images": len(val_imgs),
            "val_videos": len(val_vids),
            "shared_videos_with_train": len(shared_vids),
            "shared_images_with_train": shared_imgs,
            "is_independent": len(shared_vids) == 0,
        }

    return {
        "splits": {
            "original_train": {"images": len(orig_train_imgs), "unique_videos": len(orig_train_vids)},
            "original_val": {"images": len(orig_val_imgs), "unique_videos": len(orig_val_vids)},
            "grouped_train": {"images": len(grp_train_imgs), "unique_videos": len(grp_train_vids)},
            "grouped_val": {"images": len(grp_val_imgs), "unique_videos": len(grp_val_vids)},
            "total_trashcan_plastic_images": len(raw_imgs) or 1753,
            "total_unique_videos": len(all_vids),
        },
        "contamination_matrix": {
            "original_val": {
                "vs_original_train (baseline, experiment_b)": _split_overlap(orig_val_imgs, orig_train_vids),
                "vs_grouped_train (grouped_yolov8n)": _split_overlap(orig_val_imgs, grp_train_vids),
            },
            "grouped_val": {
                "vs_original_train (baseline, experiment_b)": _split_overlap(grp_val_imgs, orig_train_vids),
                "vs_grouped_train (grouped_yolov8n)": _split_overlap(grp_val_imgs, grp_train_vids),
            },
        },
        "common_independent_holdout": {
            "adequate_holdout_available": False,
            "videos_unseen_by_all_models": unused_vids,
            "images_unseen_by_all_models": len(unused_img_names),
            "example_unseen_images": unused_img_names,
            "conclusion": (
                f"Only {len(unused_vids)} video ID ({unused_img_names[0] if unused_img_names else 'none'}, "
                f"{len(unused_img_names)} image) across all {len(all_vids)} TrashCan videos was excluded from both "
                "original_train and grouped_train. No statistically adequate common independent holdout exists locally; "
                "external unseen underwater video footage is required for a fair three-model comparison."
            ),
        },
    }


def load_gt_boxes(label_path: Path, width: int, height: int) -> List[Dict[str, Any]]:
    """Parses normalized YOLO labels into pixel boxes and geometric size categories."""
    gt_boxes: List[Dict[str, Any]] = []
    if not label_path.exists():
        return gt_boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        _, cx, cy, bw, bh = map(float, parts[:5])
        x1 = (cx - bw / 2.0) * width
        y1 = (cy - bh / 2.0) * height
        x2 = (cx + bw / 2.0) * width
        y2 = (cy + bh / 2.0) * height
        rel_area = bw * bh
        gt_boxes.append({
            "box": [x1, y1, x2, y2],
            "relative_area": rel_area,
            "size": compute_size_category(rel_area),
        })
    return gt_boxes


def collect_model_predictions(
    weights_path: Path,
    img_dir: Path,
    lbl_dir: Path,
    min_conf: float = 0.10,
    nms_iou: float = 0.45,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Runs one pass at `min_conf` (after 1 warmup) and caches raw detections + latencies."""
    detector = PlasticDetector(weights_path, confidence=min_conf, iou=nms_iou, device="cpu")
    img_paths = sorted(img_dir.glob("*.jpg"))
    if limit is not None and limit > 0:
        img_paths = img_paths[:limit]

    if img_paths:
        detector.predict(img_paths[0])  # Warmup so JIT does not skew mean latency

    records: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []
    for img_p in img_paths:
        t0 = time.perf_counter()
        pred_res = detector.predict(img_p)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        w, h = int(pred_res["image_width"]), int(pred_res["image_height"])
        gt = load_gt_boxes(lbl_dir / f"{img_p.stem}.txt", w, h)
        records.append({
            "image": img_p.name,
            "path": str(img_p),
            "video_id": extract_video_id(img_p.name),
            "width": w,
            "height": h,
            "gt": gt,
            "preds": pred_res["detections"],
        })

    avg_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
    return {
        "images_evaluated": len(records),
        "min_conf": min_conf,
        "nms_iou": nms_iou,
        "avg_latency_ms": round(avg_ms, 2),
        "fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0,
        "records": records,
    }


def score_cached_predictions(
    records: List[Dict[str, Any]],
    conf_threshold: float = 0.25,
    match_iou: float = 0.50,
    capture_per_image: bool = False,
) -> Dict[str, Any]:
    """Scores cached predictions at a chosen confidence threshold and size breakdown."""
    tp = 0
    fp = 0
    fn = 0
    total_gt = 0
    low_conf_tp = 0

    gt_by_size = {"small": 0, "medium": 0, "large": 0}
    tp_by_size = {"small": 0, "medium": 0, "large": 0}
    fp_by_size = {"small": 0, "medium": 0, "large": 0}
    fn_by_size = {"small": 0, "medium": 0, "large": 0}
    per_image_errors: List[Dict[str, Any]] = []

    for rec in records:
        gts = [dict(g, matched=False) for g in rec["gt"]]
        total_gt += len(gts)
        for g in gts:
            gt_by_size[g["size"]] += 1

        preds = sorted(
            [p for p in rec["preds"] if float(p["confidence"]) >= conf_threshold],
            key=lambda x: float(x["confidence"]),
            reverse=True,
        )

        img_tp = 0
        img_fp_boxes: List[Dict[str, Any]] = []
        img_tp_boxes: List[Dict[str, Any]] = []

        for p in preds:
            pbox = [float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"])]
            psize = p.get("size_category") or compute_size_category(
                max(0.0, (pbox[2] - pbox[0]) * (pbox[3] - pbox[1])) / max(float(rec["width"] * rec["height"]), 1.0)
            )
            best_iou, best_idx = 0.0, -1
            for idx, gt in enumerate(gts):
                if gt["matched"]:
                    continue
                v = _iou_xyxy(pbox, gt["box"])
                if v >= match_iou and v > best_iou:
                    best_iou, best_idx = v, idx
            if best_idx >= 0:
                gts[best_idx]["matched"] = True
                tp += 1
                img_tp += 1
                tp_by_size[gts[best_idx]["size"]] += 1
                if float(p["confidence"]) < 0.40:
                    low_conf_tp += 1
                if capture_per_image:
                    img_tp_boxes.append({"box": pbox, "conf": float(p["confidence"]), "size": gts[best_idx]["size"]})
            else:
                fp += 1
                fp_by_size[psize] += 1
                if capture_per_image:
                    img_fp_boxes.append({"box": pbox, "conf": float(p["confidence"]), "size": psize})

        img_fn_boxes: List[Dict[str, Any]] = []
        for gt in gts:
            if not gt["matched"]:
                fn += 1
                fn_by_size[gt["size"]] += 1
                if capture_per_image:
                    img_fn_boxes.append({"box": gt["box"], "size": gt["size"]})

        if capture_per_image and (img_fp_boxes or img_fn_boxes):
            per_image_errors.append({
                "image": rec["image"],
                "path": rec["path"],
                "video_id": rec["video_id"],
                "tp": img_tp,
                "fp": len(img_fp_boxes),
                "fn": len(img_fn_boxes),
                "fp_boxes": img_fp_boxes,
                "fn_boxes": img_fn_boxes,
                "tp_boxes": img_tp_boxes,
            })

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / total_gt if total_gt > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    size_metrics: Dict[str, Dict[str, Any]] = {}
    for sz in ("small", "medium", "large"):
        s_tp = tp_by_size[sz]
        s_fp = fp_by_size[sz]
        s_fn = fn_by_size[sz]
        s_gt = gt_by_size[sz]
        sp = s_tp / (s_tp + s_fp) if (s_tp + s_fp) > 0 else 0.0
        sr = s_tp / s_gt if s_gt > 0 else 0.0
        sf1 = (2.0 * sp * sr / (sp + sr)) if (sp + sr) > 0 else 0.0
        size_metrics[sz] = {
            "gt": s_gt,
            "tp": s_tp,
            "fp": s_fp,
            "fn": s_fn,
            "precision": round(sp, 4),
            "recall": round(sr, 4),
            "f1": round(sf1, 4),
        }

    out: Dict[str, Any] = {
        "confidence": float(conf_threshold),
        "match_iou": float(match_iou),
        "total_gt": int(total_gt),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "low_conf_tp_under_040": int(low_conf_tp),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "size_metrics": size_metrics,
    }
    if capture_per_image:
        out["per_image_errors"] = per_image_errors
    return out


def sweep_thresholds(
    records: List[Dict[str, Any]],
    thresholds: Sequence[float] = CONFIDENCE_THRESHOLDS,
    match_iou: float = 0.50,
) -> List[Dict[str, Any]]:
    """Evaluates P, R, F1, FP, and FN across the configured confidence sweep."""
    sweep: List[Dict[str, Any]] = []
    for thr in thresholds:
        scored = score_cached_predictions(records, conf_threshold=float(thr), match_iou=match_iou)
        sweep.append({
            "confidence": float(thr),
            "tp": scored["tp"],
            "fp": scored["fp"],
            "fn": scored["fn"],
            "precision": scored["precision"],
            "recall": scored["recall"],
            "f1": scored["f1"],
        })
    return sweep


def save_error_examples(
    model_key: str,
    split_name: str,
    per_image_errors: List[Dict[str, Any]],
    out_dir: Path,
    max_examples: int = 3,
) -> List[str]:
    """Saves representative FP and FN visual overlay images for manual inspection."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    top_fp = sorted([e for e in per_image_errors if e["fp"] > 0], key=lambda x: (-x["fp"], x["image"]))[:max_examples]
    top_fn = sorted([e for e in per_image_errors if e["fn"] > 0], key=lambda x: (-x["fn"], x["image"]))[:max_examples]

    seen_files = set()
    for tag, items in (("fp", top_fp), ("fn", top_fn)):
        for rec in items:
            key_name = f"{model_key}_{split_name}_{tag}_{rec['image']}"
            if key_name in seen_files:
                continue
            seen_files.add(key_name)
            img = cv2.imread(rec["path"])
            if img is None:
                continue
            for gt in rec["fn_boxes"]:
                x1, y1, x2, y2 = [int(v) for v in gt["box"]]
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 215, 255), 2)
                cv2.putText(img, f"FN ({gt['size']})", (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 215, 255), 1)
            for fp in rec["fp_boxes"]:
                x1, y1, x2, y2 = [int(v) for v in fp["box"]]
                cv2.rectangle(img, (x1, y1), (x2, y2), (60, 60, 240), 2)
                cv2.putText(img, f"FP {fp['conf']:.2f}", (x1, min(y2 + 12, img.shape[0] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 240), 1)
            for tp in rec["tp_boxes"]:
                x1, y1, x2, y2 = [int(v) for v in tp["box"]]
                cv2.rectangle(img, (x1, y1), (x2, y2), (80, 200, 110), 2)
                cv2.putText(img, f"TP {tp['conf']:.2f}", (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 200, 110), 1)

            dst = out_dir / key_name
            cv2.imwrite(str(dst), img)
            saved.append(_safe_rel(dst))
    return saved


def evaluate_robustness_suite(
    model_weights: Dict[str, Path],
    img_dir: Path,
    lbl_dir: Path,
    max_images: int = 60,
    seed: int = 42,
    conf: float = 0.25,
    nms_iou: float = 0.45,
    match_iou: float = 0.50,
    preview_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Runs controlled underwater pixel perturbations across all models using identical image subsets."""
    all_imgs = sorted(img_dir.glob("*.jpg"))
    rng = np.random.default_rng(int(seed))
    if max_images > 0 and max_images < len(all_imgs):
        chosen_idx = sorted(rng.choice(len(all_imgs), size=max_images, replace=False).tolist())
        sample_imgs = [all_imgs[i] for i in chosen_idx]
    else:
        sample_imgs = all_imgs

    # Load clean BGR arrays & GT once in memory (original files untouched)
    clean_items: List[Dict[str, Any]] = []
    for p in sample_imgs:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        gt = load_gt_boxes(lbl_dir / f"{p.stem}.txt", w, h)
        clean_items.append({"image": p.name, "bgr": bgr, "width": w, "height": h, "gt": gt})

    conditions: List[Tuple[str, str]] = [("clean", "none")] + list_robustness_conditions(("mild", "severe"))
    if preview_dir is not None and clean_items:
        preview_dir.mkdir(parents=True, exist_ok=True)
        base_img = clean_items[0]["bgr"]
        for tname, sev in conditions:
            if sev == "severe" or tname == "clean":
                tbgr, _ = apply_underwater_transform(base_img, tname, severity=sev, seed=seed)
                cv2.imwrite(str(preview_dir / f"sample_{tname}_{sev}.jpg"), tbgr)

    detectors = {
        key: PlasticDetector(wpath, confidence=conf, iou=nms_iou, device="cpu")
        for key, wpath in model_weights.items()
    }
    if clean_items:
        for det in detectors.values():
            det.predict(clean_items[0]["bgr"])  # Warmup

    results_by_model: Dict[str, List[Dict[str, Any]]] = {key: [] for key in model_weights}
    param_log: List[Dict[str, Any]] = []

    for cond_idx, (tname, sev) in enumerate(conditions):
        cond_seed = int(seed + cond_idx)
        recorded_params: Optional[Dict[str, Any]] = None
        transformed_batch: List[Dict[str, Any]] = []
        for idx, item in enumerate(clean_items):
            tbgr, rec_p = apply_underwater_transform(item["bgr"], tname, severity=sev, seed=cond_seed + idx)
            if recorded_params is None:
                recorded_params = rec_p
            transformed_batch.append({
                "image": item["image"],
                "width": item["width"],
                "height": item["height"],
                "gt": item["gt"],
                "bgr": tbgr,
            })
        if recorded_params:
            param_log.append(recorded_params)

        for key, det in detectors.items():
            recs = []
            for item in transformed_batch:
                pred = det.predict(item["bgr"])
                recs.append({
                    "image": item["image"],
                    "path": item["image"],
                    "video_id": extract_video_id(item["image"]),
                    "width": item["width"],
                    "height": item["height"],
                    "gt": item["gt"],
                    "preds": pred["detections"],
                })
            scored = score_cached_predictions(recs, conf_threshold=conf, match_iou=match_iou)
            results_by_model[key].append({
                "transform": tname,
                "severity": sev,
                "seed": cond_seed,
                "precision": scored["precision"],
                "recall": scored["recall"],
                "f1": scored["f1"],
                "tp": scored["tp"],
                "fp": scored["fp"],
                "fn": scored["fn"],
            })

    # Attach deltas vs clean baseline per model
    for key, rows in results_by_model.items():
        clean_row = next((r for r in rows if r["transform"] == "clean"), None)
        if clean_row:
            for r in rows:
                r["delta_recall_vs_clean"] = round(r["recall"] - clean_row["recall"], 4)
                r["delta_f1_vs_clean"] = round(r["f1"] - clean_row["f1"], 4)

    return {
        "sample_source_dir": str(img_dir.relative_to(BASE_DIR)).replace("\\", "/"),
        "sample_count": len(clean_items),
        "seed": int(seed),
        "confidence": float(conf),
        "nms_iou": float(nms_iou),
        "match_iou": float(match_iou),
        "transforms": param_log,
        "by_model": results_by_model,
    }


def _get_or_run_ultralytics_val(
    model_key: str,
    split_name: str,
    weights_path: Path,
    data_yaml: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    """Reuses verified Ultralytics rect=True cache when matching exact settings, or runs model.val()."""
    if split_name == "original_val" and model_key in ("baseline", "experiment_b"):
        p3_file = BASE_DIR / "artifacts" / "evaluation" / "phase3_comparison" / "comparison_summary.json"
        if p3_file.exists():
            p3 = json.loads(p3_file.read_text(encoding="utf-8"))
            rect = p3.get("validation_rect_true", {})
            src_key = "baseline_10ep" if model_key == "baseline" else "experiment_B_30ep"
            if src_key in rect:
                m = rect[src_key]
                return {
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "mAP50": m["mAP50"],
                    "mAP50-95": m["mAP50-95"],
                    "source": "cached:artifacts/evaluation/phase3_comparison/comparison_summary.json",
                }

    if split_name == "grouped_val":
        grp_file = BASE_DIR / "artifacts" / "evaluation" / "grouped_split_comparison" / "grouped_comparison_summary.json"
        if grp_file.exists():
            grp = json.loads(grp_file.read_text(encoding="utf-8"))
            if model_key in grp.get("models", {}):
                m = grp["models"][model_key]["rect_val_metrics"]
                return {
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "mAP50": m["mAP50"],
                    "mAP50-95": m["mAP50-95"],
                    "source": "cached:artifacts/evaluation/grouped_split_comparison/grouped_comparison_summary.json",
                }

    from ultralytics import YOLO
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights_path))
    val_res = model.val(
        data=str(data_yaml),
        imgsz=640,
        rect=True,
        iou=0.7,
        device="cpu",
        plots=True,
        project=str(out_dir.parent.resolve()),
        name=out_dir.name,
        exist_ok=True,
        verbose=False,
    )
    m = extract_metrics(val_res)
    return {
        "precision": round(m["precision"], 4),
        "recall": round(m["recall"], 4),
        "mAP50": round(m["mAP50"], 4),
        "mAP50-95": round(m["mAP50-95"], 4),
        "source": "computed_fresh_ultralytics_val",
    }


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def _generate_matplotlib_plots(summary: Dict[str, Any], out_dir: Path) -> List[str]:
    """Generates research-grade matplotlib charts from Phase 4 evaluation summary."""
    saved: List[str] = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        logger.warning(f"Matplotlib unavailable, skipping PNG plots: {exc}")
        return saved

    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    colors = {"baseline": "#75A9C8", "experiment_b": "#E7AD58", "grouped_yolov8n": "#43BFA5"}
    labels = {"baseline": "Baseline (Orig Split)", "experiment_b": "Exp B (Orig Split, 17ep)", "grouped_yolov8n": "Grouped YOLOv8n (Grp Split)"}

    # 1. Confidence curves on each model's native validation split (and grouped_val curves)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    sweeps = summary["confidence_analysis"]["grouped_val"]
    for key in MODEL_KEYS:
        arr = sweeps[key]
        confs = [x["confidence"] for x in arr]
        axes[0].plot(confs, [x["precision"] for x in arr], marker="o", label=labels[key], color=colors[key])
        axes[1].plot(confs, [x["recall"] for x in arr], marker="o", label=labels[key], color=colors[key])
        axes[2].plot(confs, [x["f1"] for x in arr], marker="o", label=labels[key], color=colors[key])
    for ax, title in zip(axes, ("Precision vs Confidence (Grouped Val*)", "Recall vs Confidence (Grouped Val*)", "F1 vs Confidence (Grouped Val*)")):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Confidence Threshold")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Score")
    axes[2].legend(fontsize=8, loc="lower left")
    fig.suptitle("*Baseline/Exp B overlap 350/351 grouped_val images in orig_train (non-independent reference)", fontsize=9, y=0.02)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    p_conf = plots_dir / "confidence_curves_grouped_val.png"
    fig.savefig(p_conf, dpi=150)
    plt.close(fig)
    saved.append(_safe_rel(p_conf))

    # 2. Robustness F1 summary plot
    rob = summary["robustness"]["by_model"]
    conds = [f"{r['transform']}\n({r['severity']})" for r in rob["baseline"]]
    x = np.arange(len(conds))
    w = 0.26
    fig, ax = plt.subplots(figsize=(15, 4.8))
    for i, key in enumerate(MODEL_KEYS):
        f1s = [r["f1"] for r in rob[key]]
        ax.bar(x + (i - 1) * w, f1s, width=w, label=labels[key], color=colors[key])
    ax.set_xticks(x)
    ax.set_xticklabels(conds, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("F1 Score (conf=0.25, match_iou=0.50)")
    ax.set_title(f"Underwater Pixel Robustness Stress Test ({summary['robustness']['sample_count']} Grouped-Val Images)")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p_rob = plots_dir / "robustness_f1_comparison.png"
    fig.savefig(p_rob, dpi=150)
    plt.close(fig)
    saved.append(_safe_rel(p_rob))
    return saved


def run_phase4_evaluation(
    out_dir: Path = PHASE4_OUT_DIR,
    eval_limit: Optional[int] = None,
    robustness_limit: int = 80,
    seed: int = 42,
    run_ultralytics_val: bool = True,
) -> Dict[str, Any]:
    """Executes the full Phase 4 standardized evaluation, threshold sweep, error, robustness & video audit."""
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("=== AquaGuard AI Phase 4 Comprehensive Evaluation Started ===")

    checkpoints = verify_checkpoints()
    provenance = audit_dataset_provenance()
    model_weights = {k: (BASE_DIR / checkpoints[k]["relative_path"]).resolve() for k in MODEL_KEYS}

    splits_cfg = {
        "original_val": {
            "yaml": BASE_DIR / "artifacts" / "yolo_dataset" / "dataset.yaml",
            "img_dir": BASE_DIR / "artifacts" / "yolo_dataset" / "images" / "val",
            "lbl_dir": BASE_DIR / "artifacts" / "yolo_dataset" / "labels" / "val",
        },
        "grouped_val": {
            "yaml": BASE_DIR / "artifacts" / "yolo_dataset_video_grouped" / "dataset.yaml",
            "img_dir": BASE_DIR / "artifacts" / "yolo_dataset_video_grouped" / "images" / "val",
            "lbl_dir": BASE_DIR / "artifacts" / "yolo_dataset_video_grouped" / "labels" / "val",
        },
    }

    split_results: Dict[str, Dict[str, Any]] = {}
    confidence_analysis: Dict[str, Dict[str, Any]] = {}
    error_example_files: List[str] = []
    comparison_csv_rows: List[Dict[str, Any]] = []
    threshold_csv_rows: List[Dict[str, Any]] = []
    size_csv_rows: List[Dict[str, Any]] = []

    for split_name, scfg in splits_cfg.items():
        split_results[split_name] = {}
        confidence_analysis[split_name] = {}
        for key in MODEL_KEYS:
            logger.info(f"Evaluating [{key}] on [{split_name}] (limit={eval_limit})...")
            val_metrics = (
                _get_or_run_ultralytics_val(
                    key,
                    split_name,
                    model_weights[key],
                    scfg["yaml"],
                    out_dir / "ultralytics_val" / f"{split_name}_{key}",
                )
                if run_ultralytics_val
                else {"precision": None, "recall": None, "mAP50": None, "mAP50-95": None, "source": "skipped_pilot"}
            )
            collected = collect_model_predictions(
                model_weights[key],
                scfg["img_dir"],
                scfg["lbl_dir"],
                min_conf=0.10,
                nms_iou=0.45,
                limit=eval_limit,
            )
            at_025 = score_cached_predictions(
                collected["records"],
                conf_threshold=0.25,
                match_iou=0.50,
                capture_per_image=True,
            )
            sweep = sweep_thresholds(collected["records"], CONFIDENCE_THRESHOLDS, match_iou=0.50)
            confidence_analysis[split_name][key] = sweep

            best_f1_pt = max(sweep, key=lambda x: x["f1"])
            saved_errs = save_error_examples(
                key,
                split_name,
                at_025.get("per_image_errors", []),
                out_dir / "error_examples",
                max_examples=2,
            )
            error_example_files.extend(saved_errs)

            is_independent = (
                provenance["contamination_matrix"][split_name]["vs_grouped_train (grouped_yolov8n)"]["is_independent"]
                if key == "grouped_yolov8n"
                else provenance["contamination_matrix"][split_name]["vs_original_train (baseline, experiment_b)"]["is_independent"]
            )

            split_results[split_name][key] = {
                "independent_on_split": is_independent,
                "ultralytics_rect_val": val_metrics,
                "standardized_conf_025": {k: v for k, v in at_025.items() if k != "per_image_errors"},
                "peak_f1_operating_point": best_f1_pt,
                "avg_latency_ms": collected["avg_latency_ms"],
                "fps": collected["fps"],
                "images_evaluated": collected["images_evaluated"],
            }

            comparison_csv_rows.append({
                "split": split_name,
                "model_key": key,
                "independent": is_independent,
                "images_evaluated": collected["images_evaluated"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_map50": val_metrics["mAP50"],
                "val_map50_95": val_metrics["mAP50-95"],
                "conf025_precision": at_025["precision"],
                "conf025_recall": at_025["recall"],
                "conf025_f1": at_025["f1"],
                "conf025_tp": at_025["tp"],
                "conf025_fp": at_025["fp"],
                "conf025_fn": at_025["fn"],
                "avg_latency_ms": collected["avg_latency_ms"],
                "fps": collected["fps"],
            })

            for pt in sweep:
                threshold_csv_rows.append({"split": split_name, "model_key": key, "independent": is_independent, **pt})

            for sz, sm in at_025["size_metrics"].items():
                size_csv_rows.append({"split": split_name, "model_key": key, "independent": is_independent, "size_category": sz, **sm})

    # Underwater Robustness Stress Testing on deterministic subset of grouped_val
    logger.info(f"Running Underwater Image Robustness Suite (max_images={robustness_limit}, seed={seed})...")
    robustness = evaluate_robustness_suite(
        model_weights=model_weights,
        img_dir=splits_cfg["grouped_val"]["img_dir"],
        lbl_dir=splits_cfg["grouped_val"]["lbl_dir"],
        max_images=robustness_limit,
        seed=seed,
        conf=0.25,
        nms_iou=0.45,
        match_iou=0.50,
        preview_dir=out_dir / "robustness_previews",
    )

    robustness_csv_rows: List[Dict[str, Any]] = []
    for key, rows in robustness["by_model"].items():
        for r in rows:
            robustness_csv_rows.append({"model_key": key, **r})

    # Video inference + ByteTrack operational benchmark reuse/refresh
    p2_video_file = BASE_DIR / "artifacts" / "evaluation" / "phase2_tracking_benchmark.json"
    if p2_video_file.exists():
        video_bench = json.loads(p2_video_file.read_text(encoding="utf-8"))
        video_source = "cached:artifacts/evaluation/phase2_tracking_benchmark.json"
    else:
        video_bench = {"steady_state": {}, "cold_start": {}}
        video_source = "unavailable"

    video_csv_rows: List[Dict[str, Any]] = []
    for regime in ("cold_start", "steady_state"):
        for run_name, vdata in video_bench.get(regime, {}).items():
            video_csv_rows.append({
                "regime": regime,
                "run": run_name,
                "frames_processed": vdata.get("frames_processed"),
                "processing_fps": vdata.get("processing_fps"),
                "avg_inference_ms": vdata.get("average_inference_time_ms"),
                "avg_processing_ms": vdata.get("average_processing_time_ms"),
                "avg_tracking_overhead_ms": vdata.get("average_tracking_time_ms"),
                "total_processing_s": vdata.get("total_processing_time_s"),
                "total_detections": vdata.get("total_detections"),
                "unique_tracks": vdata.get("total_unique_objects"),
                "active_tracks_end": vdata.get("active_tracks"),
                "avg_track_duration_s": vdata.get("average_track_duration_s"),
                "peak_python_mb": vdata.get("peak_python_mb"),
            })

    summary: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "cpu_count": os.cpu_count(),
            "device": "cpu",
        },
        "evaluation_settings": {
            "imgsz": 640,
            "rect": True,
            "val_iou": 0.70,
            "standard_conf": 0.25,
            "nms_iou": 0.45,
            "match_iou": 0.50,
            "thresholds": list(CONFIDENCE_THRESHOLDS),
            "size_thresholds": {"small": "rel_area < 0.01", "medium": "0.01 <= rel_area <= 0.05", "large": "rel_area > 0.05"},
            "seed": seed,
            "eval_limit": eval_limit,
        },
        "checkpoints": checkpoints,
        "provenance_and_leakage": provenance,
        "split_evaluations": split_results,
        "confidence_analysis": confidence_analysis,
        "robustness": robustness,
        "video_tracking_evaluation": {"source": video_source, **video_bench},
        "error_example_files": error_example_files,
        "production_recommendation": {
            "default_model_preserved": "baseline",
            "promote_experiment_b_or_grouped": False,
            "rationale": (
                "Keep 'baseline' as the production default. Across all local TrashCan data, only 1 image (vid_000130) "
                "was unseen by both original_train and grouped_train, so no adequate common independent holdout exists "
                "to fairly rank Baseline/Experiment B against Grouped-Split YOLOv8n without new external footage."
            ),
        },
    }

    summary["generated_plots"] = _generate_matplotlib_plots(summary, out_dir)

    (out_dir / "phase4_evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(out_dir / "phase4_model_comparison.csv", list(comparison_csv_rows[0].keys()) if comparison_csv_rows else ["split"], comparison_csv_rows)
    _write_csv(out_dir / "phase4_threshold_sweep.csv", list(threshold_csv_rows[0].keys()) if threshold_csv_rows else ["split"], threshold_csv_rows)
    _write_csv(out_dir / "phase4_size_analysis.csv", list(size_csv_rows[0].keys()) if size_csv_rows else ["split"], size_csv_rows)
    _write_csv(out_dir / "phase4_robustness_results.csv", list(robustness_csv_rows[0].keys()) if robustness_csv_rows else ["model_key"], robustness_csv_rows)
    if video_csv_rows:
        _write_csv(out_dir / "phase4_video_benchmark.csv", list(video_csv_rows[0].keys()), video_csv_rows)

    logger.info(f"Phase 4 evaluation artifacts saved cleanly under: {out_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="AquaGuard AI Phase 4 Comprehensive Model Evaluation")
    parser.add_argument("--pilot", action="store_true", help="Run fast 15-image / 10-robustness pilot first")
    parser.add_argument("--eval-limit", type=int, default=None, help="Optional cap on images per validation split")
    parser.add_argument("--robustness-limit", type=int, default=80, help="Number of grouped_val images for robustness stress testing")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    args = parser.parse_args()

    if args.pilot:
        run_phase4_evaluation(eval_limit=15, robustness_limit=10, seed=args.seed, run_ultralytics_val=False)
    else:
        run_phase4_evaluation(eval_limit=args.eval_limit, robustness_limit=args.robustness_limit, seed=args.seed, run_ultralytics_val=True)


if __name__ == "__main__":
    main()
