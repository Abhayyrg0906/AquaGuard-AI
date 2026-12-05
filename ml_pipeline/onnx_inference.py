"""AquaGuard AI - Phase 2: ONNX Runtime Inference Engine.

Provides standalone CPU inference using ONNX Runtime (`onnxruntime.InferenceSession`)
for exported YOLOv8n models while preserving exact output format compatibility with
`ml_pipeline.inference.PlasticDetector`.
"""

import argparse
import ast
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ml_pipeline.config import configure_environment
from ml_pipeline.inference import SUPPORTED_IMAGE_EXTENSIONS, compute_size_category

configure_environment()

try:
    import onnxruntime as ort
except ImportError:
    ort = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _parse_names_metadata(raw_names: Optional[str]) -> Dict[int, str]:
    """Parses YOLO `names` metadata string stored in ONNX custom metadata."""
    if not raw_names:
        return {0: "plastic"}
    try:
        parsed = ast.literal_eval(raw_names)
        if isinstance(parsed, dict):
            return {int(k): str(v) for k, v in parsed.items()}
        if isinstance(parsed, list):
            return {idx: str(val) for idx, val in enumerate(parsed)}
    except Exception:
        pass
    return {0: "plastic"}


def _letterbox_bgr(
    image_bgr: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resizes and pads a BGR image to `new_shape` preserving aspect ratio.

    Matches Ultralytics LetterBox (center-padded with gray 114) so ONNX inputs
    align identically with PyTorch inference preprocessing.
    """
    src_h, src_w = image_bgr.shape[:2]
    target_h, target_w = new_shape

    ratio = min(target_h / src_h, target_w / src_w)
    unpad_w = int(round(src_w * ratio))
    unpad_h = int(round(src_h * ratio))

    dw = (target_w - unpad_w) / 2.0
    dh = (target_h - unpad_h) / 2.0

    if (src_w, src_h) != (unpad_w, unpad_h):
        interp = cv2.INTER_LINEAR if ratio > 1.0 else cv2.INTER_AREA
        resized = cv2.resize(image_bgr, (unpad_w, unpad_h), interpolation=interp)
    else:
        resized = image_bgr

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=color,
    )
    # Guarantee exact shape due to rounding edge cases
    if padded.shape[:2] != (target_h, target_w):
        padded = cv2.resize(padded, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    return padded, ratio, (left, top)


def _nms_boxes_xyxy(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> List[int]:
    """Performs Non-Maximum Suppression on [N, 4] xyxy boxes in pure NumPy."""
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        inter = inter_w * inter_h

        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)

        remaining = np.where(iou <= iou_threshold)[0]
        order = order[remaining + 1]

    return keep


class ONNXPlasticDetector:
    """ONNX Runtime CPU inference engine compatible with `PlasticDetector`."""

    def __init__(
        self,
        model_path: Union[str, Path],
        confidence: float = 0.25,
        iou: float = 0.45,
        providers: Optional[List[str]] = None,
        intra_op_num_threads: Optional[int] = None,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists() or not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model file not found at: {self.model_path}")

        if ort is None:
            raise ImportError("onnxruntime package is missing. Run 'pip install onnxruntime'.")

        self.confidence = confidence
        self.iou = iou
        self.providers = providers or ["CPUExecutionProvider"]

        sess_options = ort.SessionOptions()
        if intra_op_num_threads is not None and intra_op_num_threads > 0:
            sess_options.intra_op_num_threads = intra_op_num_threads

        logger.info(f"Loading ONNX model into ONNX Runtime from: {self.model_path}")
        load_start = time.perf_counter()
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=self.providers,
        )
        self.load_time_ms = round((time.perf_counter() - load_start) * 1000.0, 2)

        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        self.output_name = self.session.get_outputs()[0].name

        shape = input_meta.shape
        self.input_height = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 640
        self.input_width = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 640

        custom_meta = self.session.get_modelmeta().custom_metadata_map or {}
        self.names = _parse_names_metadata(custom_meta.get("names"))

    def _load_bgr_image(self, source: Union[str, Path, np.ndarray]) -> Tuple[np.ndarray, str]:
        """Validates input image source and returns BGR uint8 ndarray plus source label."""
        if isinstance(source, (str, Path)):
            img_path = Path(source)
            if not img_path.exists() or not img_path.is_file():
                raise FileNotFoundError(f"Input image path does not exist: {img_path}")
            # Verify via PIL first for strict corrupt-image detection, then decode BGR for YOLO consistency
            try:
                with Image.open(img_path) as pil_img:
                    pil_img.verify()
                img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if img_bgr is None or img_bgr.size == 0:
                    raise ValueError(f"OpenCV failed to decode image at {img_path}")
            except Exception as exc:
                raise ValueError(f"Failed to read image at {img_path}: {exc}") from exc
            return img_bgr, str(img_path)

        if isinstance(source, np.ndarray):
            if source.size == 0 or len(source.shape) < 2:
                raise ValueError("Input numpy array is empty or has invalid shape.")
            if len(source.shape) == 2:
                return cv2.cvtColor(source, cv2.COLOR_GRAY2BGR), "numpy_array"
            if source.shape[2] == 4:
                return cv2.cvtColor(source, cv2.COLOR_BGRA2BGR), "numpy_array"
            return source, "numpy_array"

        raise ValueError("Input source must be an image file path or a numpy array.")

    def _preprocess(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        """Applies letterbox resize, BGR->RGB conversion, [0,1] normalization, and NCHW layout."""
        padded, ratio, pad = _letterbox_bgr(
            img_bgr,
            new_shape=(self.input_height, self.input_width),
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        nchw = np.ascontiguousarray(chw[None, ...])
        return nchw, ratio, pad

    def _postprocess(
        self,
        raw_output: np.ndarray,
        orig_w: int,
        orig_h: int,
        ratio: float,
        pad: Tuple[float, float],
    ) -> List[Dict[str, Any]]:
        """Decodes YOLOv8 output `(1, 4+C, N)` -> normalized detections list."""
        preds = np.squeeze(raw_output, axis=0)
        if preds.ndim != 2:
            return []

        # Ultralytics YOLOv8 export outputs (4 + num_classes, num_anchors), e.g. (5, 8400)
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T  # -> (num_anchors, 4 + num_classes)

        if preds.shape[1] < 5:
            return []

        boxes_cxcywh = preds[:, :4]
        class_scores = preds[:, 4:]

        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_scores)), class_ids]

        mask = confidences >= self.confidence
        if not np.any(mask):
            return []

        boxes_cxcywh = boxes_cxcywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        # Convert cx, cy, w, h -> x1, y1, x2, y2 in letterbox coordinates
        cx = boxes_cxcywh[:, 0]
        cy = boxes_cxcywh[:, 1]
        bw = boxes_cxcywh[:, 2]
        bh = boxes_cxcywh[:, 3]
        x1 = cx - bw / 2.0
        y1 = cy - bh / 2.0
        x2 = cx + bw / 2.0
        y2 = cy + bh / 2.0
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        # Class-aware NMS
        keep_indices: List[int] = []
        for cls_id in np.unique(class_ids):
            cls_mask = np.where(class_ids == cls_id)[0]
            cls_kept = _nms_boxes_xyxy(boxes_xyxy[cls_mask], confidences[cls_mask], self.iou)
            keep_indices.extend(cls_mask[k] for k in cls_kept)

        # Sort kept indices by descending confidence
        keep_indices.sort(key=lambda idx: float(confidences[idx]), reverse=True)

        pad_x, pad_y = pad
        total_img_area = float(orig_w * orig_h) if (orig_w > 0 and orig_h > 0) else 1.0
        detections: List[Dict[str, Any]] = []

        for idx in keep_indices:
            bx1, by1, bx2, by2 = boxes_xyxy[idx]
            # Rescale from letterbox space to original image space
            ox1 = float(np.clip((bx1 - pad_x) / ratio, 0.0, float(orig_w)))
            oy1 = float(np.clip((by1 - pad_y) / ratio, 0.0, float(orig_h)))
            ox2 = float(np.clip((bx2 - pad_x) / ratio, 0.0, float(orig_w)))
            oy2 = float(np.clip((by2 - pad_y) / ratio, 0.0, float(orig_h)))

            rx1 = float(round(ox1, 2))
            ry1 = float(round(oy1, 2))
            rx2 = float(round(ox2, 2))
            ry2 = float(round(oy2, 2))

            bbox_w = max(0.0, rx2 - rx1)
            bbox_h = max(0.0, ry2 - ry1)
            bbox_area = float(round(bbox_w * bbox_h, 2))
            relative_area = float(round(bbox_area / total_img_area, 6))
            size_category = compute_size_category(relative_area)

            cid = int(class_ids[idx])
            cname = self.names.get(cid, f"class_{cid}")

            detections.append(
                {
                    "class_id": cid,
                    "class_name": cname,
                    "confidence": float(round(float(confidences[idx]), 4)),
                    "x1": rx1,
                    "y1": ry1,
                    "x2": rx2,
                    "y2": ry2,
                    "bbox_area": bbox_area,
                    "relative_area": relative_area,
                    "size_category": size_category,
                }
            )

        return detections

    def predict(self, source: Union[str, Path, np.ndarray]) -> Dict[str, Any]:
        """Runs ONNX Runtime inference on an image path or numpy array."""
        img_bgr, source_name = self._load_bgr_image(source)
        img_height, img_width = img_bgr.shape[:2]

        start_time = time.perf_counter()
        input_tensor, ratio, pad = self._preprocess(img_bgr)
        raw_outputs = self.session.run([self.output_name], {self.input_name: input_tensor})
        detections = self._postprocess(
            raw_outputs[0],
            orig_w=img_width,
            orig_h=img_height,
            ratio=ratio,
            pad=pad,
        )
        inference_time_ms = (time.perf_counter() - start_time) * 1000.0

        return {
            "source": source_name,
            "image_width": int(img_width),
            "image_height": int(img_height),
            "detection_count": len(detections),
            "detections": detections,
            "inference_time_ms": float(round(inference_time_ms, 2)),
        }

    def annotate(self, source: Union[str, Path, np.ndarray], output_path: Union[str, Path]) -> Dict[str, Any]:
        """Runs ONNX prediction, draws bounding boxes, saves output, and returns prediction dict."""
        pred_res = self.predict(source)

        if isinstance(source, (str, Path)):
            img = Image.open(source).convert("RGB")
        elif isinstance(source, np.ndarray):
            rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
        else:
            raise ValueError("Input source must be an image file path or a numpy array.")

        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None

        for det in pred_res["detections"]:
            x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)

            size_tag = f" [{det.get('size_category', '')}]" if det.get("size_category") else ""
            label = f"{det['class_name']}{size_tag} {det['confidence']:.2f}"

            try:
                bbox = draw.textbbox((0, 0), label, font=font)
                text_w = bbox[2] - bbox[0]
                text_h = bbox[3] - bbox[1]
            except Exception:
                text_w, text_h = len(label) * 6, 12

            label_y = max(0, y1 - text_h - 4)
            draw.rectangle([x1, label_y, x1 + text_w + 4, y1], fill="red")
            draw.text((x1 + 2, label_y + 2), label, fill="white", font=font)

        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_p)
        logger.info(f"ONNX annotated output image saved to: {out_p}")
        return pred_res


def process_video_onnx(
    model_path: Union[str, Path],
    source_path: Union[str, Path],
    output_path: Union[str, Path],
    confidence: float = 0.25,
    iou: float = 0.45,
) -> Dict[str, Any]:
    """Processes a video sequentially using ONNX Runtime inference."""
    s_path = Path(source_path)
    o_path = Path(output_path)
    m_path = Path(model_path)

    if not m_path.exists() or not m_path.is_file():
        raise FileNotFoundError(f"ONNX model path does not exist: {m_path}")
    if not s_path.exists() or not s_path.is_file():
        raise FileNotFoundError(f"Source video does not exist: {s_path}")

    o_path.parent.mkdir(parents=True, exist_ok=True)

    detector = ONNXPlasticDetector(model_path=m_path, confidence=confidence, iou=iou)
    cap = cv2.VideoCapture(str(s_path))
    if not cap.isOpened():
        raise IOError(f"Failed to open video source: {s_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(o_path), fourcc, fps, (width, height))
    if not out.isOpened():
        cap.release()
        raise IOError(f"Failed to initialize VideoWriter at: {o_path}")

    start_time = time.perf_counter()
    frame_count = 0
    total_detections = 0
    sum_inference_ms = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            pred_res = detector.predict(frame)
            sum_inference_ms += pred_res["inference_time_ms"]

            for det in pred_res["detections"]:
                x1, y1, x2, y2 = int(det["x1"]), int(det["y1"]), int(det["x2"]), int(det["y2"])
                total_detections += 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                label = f"{det['class_name']} {det['confidence']:.2f}"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, max(y1 - h - 10, 0)), (x1 + w, y1), (0, 0, 255), -1)
                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            out.write(frame)
    finally:
        cap.release()
        out.release()

    total_time_s = time.perf_counter() - start_time
    avg_inf_ms = sum_inference_ms / frame_count if frame_count > 0 else 0.0
    avg_proc_ms = (total_time_s * 1000.0) / frame_count if frame_count > 0 else 0.0

    return {
        "frames_processed": frame_count,
        "total_detections": total_detections,
        "average_inference_time_ms": float(round(avg_inf_ms, 2)),
        "average_processing_time_ms": float(round(avg_proc_ms, 2)),
        "total_processing_time_s": float(round(total_time_s, 2)),
        "processing_fps": float(round(frame_count / total_time_s, 2)) if total_time_s > 0 else 0.0,
        "output_path": str(o_path.resolve()).replace("\\", "/"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AquaGuard AI - ONNX Runtime Inference CLI")
    parser.add_argument(
        "--model",
        type=str,
        default="artifacts/training/onnx/best.onnx",
        help="Path to exported ONNX model (.onnx)",
    )
    parser.add_argument("--source", type=str, required=True, help="Path to input image")
    parser.add_argument("--output", type=str, default=None, help="Optional annotated output path")
    parser.add_argument("--confidence", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    args = parser.parse_args()

    try:
        detector = ONNXPlasticDetector(
            model_path=args.model,
            confidence=args.confidence,
            iou=args.iou,
        )
        if args.output:
            res = detector.annotate(args.source, args.output)
        else:
            res = detector.predict(args.source)
        print(json.dumps(res, indent=4))
    except Exception as exc:
        logger.error(f"ONNX inference failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
