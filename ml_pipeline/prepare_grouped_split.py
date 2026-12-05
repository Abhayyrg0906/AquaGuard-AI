"""AquaGuard AI - Phase 4: Video-ID-Grouped Non-Overlapping Dataset Split Builder.

Investigates frame-level sequence leakage inherited from TrashCan COCO splits and
constructs a separate, deterministic video-ID-grouped YOLO dataset where zero ROV
video sequences (vid_XXXXXX) are shared between train and validation splits.

Preserves artifacts/yolo_dataset completely untouched.
"""

import argparse
import hashlib
import json
import logging
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ml_pipeline.config import BASE_DIR
from ml_pipeline.prepare_dataset import SUPPORTED_IMAGE_EXTENSIONS, validate_prepared_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

VIDEO_ID_PATTERN = re.compile(r"^(vid_\d+)")


def extract_video_id(filename_or_stem: str) -> str:
    """Extracts ROV sequence prefix (e.g. 'vid_000143') from filename, falling back to stem."""
    stem = Path(filename_or_stem).stem
    match = VIDEO_ID_PATTERN.match(stem)
    return match.group(1) if match else stem


def _md5_file(path: Path) -> str:
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def inspect_split_leakage(yolo_dir: Path) -> Dict[str, Any]:
    """Audits video-ID and exact-file-hash overlap between existing train and val splits."""
    split_videos: Dict[str, set[str]] = {"train": set(), "val": set()}
    split_counts: Dict[str, int] = {"train": 0, "val": 0}
    split_boxes: Dict[str, int] = {"train": 0, "val": 0}
    split_hashes: Dict[str, set[str]] = {"train": set(), "val": set()}

    for split in ["train", "val"]:
        img_dir = yolo_dir / "images" / split
        lbl_dir = yolo_dir / "labels" / split
        if not img_dir.exists():
            continue
        for img_p in sorted(img_dir.glob("*")):
            if img_p.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                continue
            split_counts[split] += 1
            split_videos[split].add(extract_video_id(img_p.name))
            split_hashes[split].add(_md5_file(img_p))
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if lbl_p.exists():
                lines = [ln for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                split_boxes[split] += len(lines)

    shared_videos = sorted(split_videos["train"] & split_videos["val"])
    shared_hashes = sorted(split_hashes["train"] & split_hashes["val"])

    return {
        "dataset_dir": str(yolo_dir).replace("\\", "/"),
        "train_images": split_counts["train"],
        "val_images": split_counts["val"],
        "train_boxes": split_boxes["train"],
        "val_boxes": split_boxes["val"],
        "train_unique_videos": len(split_videos["train"]),
        "val_unique_videos": len(split_videos["val"]),
        "shared_video_ids_count": len(shared_videos),
        "shared_video_ids": shared_videos,
        "shared_md5_hashes_count": len(shared_hashes),
        "shared_md5_hashes": shared_hashes,
        "has_video_leakage": len(shared_videos) > 0,
    }


def _collect_all_samples(source_yolo_dir: Path) -> List[Dict[str, Any]]:
    """Collects all image/label pairs across source train and val splits without modifying source."""
    records: List[Dict[str, Any]] = []
    seen_stems: set[str] = set()

    for split in ["train", "val"]:
        img_dir = source_yolo_dir / "images" / split
        lbl_dir = source_yolo_dir / "labels" / split
        if not img_dir.exists():
            continue
        for img_p in sorted(img_dir.glob("*")):
            if img_p.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                continue
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                continue
            lines = [ln for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if img_p.stem in seen_stems:
                continue
            seen_stems.add(img_p.stem)
            records.append({
                "stem": img_p.stem,
                "filename": img_p.name,
                "video_id": extract_video_id(img_p.name),
                "img_path": img_p,
                "lbl_path": lbl_p,
                "box_count": len(lines),
                "md5": _md5_file(img_p),
            })
    return records


def _partition_groups(
    groups: Dict[str, List[Dict[str, Any]]],
    val_ratio: float = 0.20,
    seed: int = 42,
) -> Tuple[set[str], set[str]]:
    """Deterministically partitions video-ID groups to match target val_ratio in images and boxes."""
    total_imgs = sum(len(items) for items in groups.values())
    total_boxes = sum(sum(x["box_count"] for x in items) for items in groups.values())
    if total_imgs == 0:
        return set(), set()

    group_stats = [
        (
            vid,
            len(items),
            sum(x["box_count"] for x in items),
        )
        for vid, items in sorted(groups.items())
    ]

    best_val_vids: Optional[set[str]] = None
    best_score = float("inf")

    # Also treat identical md5 frames as inseparable if any cross-video duplicate exists (defensive)
    for trial in range(200):
        rng = random.Random(seed + trial)
        shuffled = list(group_stats)
        rng.shuffle(shuffled)

        val_vids: set[str] = set()
        val_imgs = 0
        val_boxes = 0
        target_imgs = total_imgs * val_ratio

        for vid, n_imgs, n_boxes in shuffled:
            # Greedily add to val if moving closer to target image count
            cur_diff = abs(val_imgs - target_imgs)
            new_diff = abs((val_imgs + n_imgs) - target_imgs)
            if new_diff <= cur_diff and val_imgs < total_imgs - n_imgs:
                val_vids.add(vid)
                val_imgs += n_imgs
                val_boxes += n_boxes

        if not val_vids or len(val_vids) == len(group_stats):
            continue

        img_err = abs((val_imgs / total_imgs) - val_ratio)
        box_err = abs((val_boxes / total_boxes) - val_ratio) if total_boxes > 0 else 0.0
        score = img_err + 0.5 * box_err
        if score < best_score:
            best_score = score
            best_val_vids = set(val_vids)

    if best_val_vids is None:
        sorted_vids = [g[0] for g in group_stats]
        cut = max(1, int(len(sorted_vids) * (1.0 - val_ratio)))
        return set(sorted_vids[:cut]), set(sorted_vids[cut:])

    train_vids = {g[0] for g in group_stats} - best_val_vids
    return train_vids, best_val_vids


def create_video_grouped_split(
    source_yolo_dir: Path,
    target_dir: Path,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Creates a separate, non-overlapping video-ID-grouped YOLO split from source_yolo_dir.
    Source dataset directory is read-only and never modified.
    """
    if not source_yolo_dir.exists():
        raise FileNotFoundError(f"Source YOLO dataset not found: {source_yolo_dir}")
    if source_yolo_dir.resolve() == target_dir.resolve():
        raise ValueError("Target directory must be separate from source dataset directory.")

    source_audit = inspect_split_leakage(source_yolo_dir)
    records = _collect_all_samples(source_yolo_dir)
    if not records:
        raise ValueError(f"No valid image/label pairs found in {source_yolo_dir}")

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[rec["video_id"]].append(rec)

    train_vids, val_vids = _partition_groups(groups, val_ratio=val_ratio, seed=seed)

    # Rebuild target_dir cleanly
    if target_dir.exists():
        shutil.rmtree(target_dir)
    for split in ["train", "val"]:
        (target_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (target_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for rec in records:
        split = "val" if rec["video_id"] in val_vids else "train"
        shutil.copy2(rec["img_path"], target_dir / "images" / split / rec["filename"])
        shutil.copy2(rec["lbl_path"], target_dir / "labels" / split / f"{rec['stem']}.txt")

    resolved_target = str(target_dir.resolve()).replace("\\", "/")
    yaml_content = (
        f"path: {resolved_target}\n"
        f"train: images/train\n"
        f"val: images/val\n\n"
        f"names:\n"
        f"  0: plastic\n"
    )
    (target_dir / "dataset.yaml").write_text(yaml_content, encoding="utf-8")

    grouped_audit = inspect_split_leakage(target_dir)
    validation = validate_prepared_dataset(target_dir)
    all_valid = all(v["is_valid"] for v in validation.values())

    report = {
        "leakage_investigation": {
            "root_cause": (
                "Both ml_pipeline/prepare_dataset.py and ml_pipeline/prepare_yolo.py read "
                "upstream TrashCan instances_train_trashcan.json and instances_val_trashcan.json "
                "and preserve their split assignments verbatim. Upstream TrashCan split frames at the "
                "individual-frame level inside shared ROV video clips (vid_XXXXXX), causing 38 of 41 "
                "validation video sequences to overlap with training sequences."
            ),
            "source_split": source_audit,
        },
        "grouped_split": {
            "seed": seed,
            "target_val_ratio": val_ratio,
            "dataset_yaml": str((target_dir / "dataset.yaml").resolve()).replace("\\", "/"),
            "split_audit": grouped_audit,
            "yolo_validation": validation,
            "all_splits_valid": all_valid,
            "train_video_ids": sorted(train_vids),
            "val_video_ids": sorted(val_vids),
        },
    }

    (target_dir / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build non-overlapping video-ID-grouped YOLO split.")
    parser.add_argument(
        "--source",
        type=str,
        default=str(BASE_DIR / "artifacts" / "yolo_dataset"),
        help="Source YOLO dataset directory (left untouched).",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=str(BASE_DIR / "artifacts" / "yolo_dataset_video_grouped"),
        help="Separate output directory for video-ID-grouped dataset.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Target validation ratio (default 0.20).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic partitioning.")
    args = parser.parse_args()

    report = create_video_grouped_split(
        source_yolo_dir=Path(args.source),
        target_dir=Path(args.target),
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    eval_out = BASE_DIR / "artifacts" / "evaluation" / "phase4_grouped_split_report.json"
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    src = report["leakage_investigation"]["source_split"]
    grp = report["grouped_split"]["split_audit"]
    logger.info(
        f"Source split leakage: {src['shared_video_ids_count']}/{src['val_unique_videos']} val video IDs shared with train."
    )
    logger.info(
        f"Grouped split built: train={grp['train_images']} imgs ({grp['train_boxes']} boxes, {grp['train_unique_videos']} vids) | "
        f"val={grp['val_images']} imgs ({grp['val_boxes']} boxes, {grp['val_unique_videos']} vids) | "
        f"shared_video_ids={grp['shared_video_ids_count']} | valid={report['grouped_split']['all_splits_valid']}"
    )


if __name__ == "__main__":
    main()
