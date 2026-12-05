"""AquaGuard AI - Phase 2: YOLOv8n ONNX Model Export Utility.

Exports an existing PyTorch `.pt` YOLO checkpoint to CPU-compatible ONNX format
without modifying or overwriting the source checkpoint directory.
"""

import argparse
import logging
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Union

from ml_pipeline.config import configure_environment, ensure_yolo_config_dir

configure_environment()

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

try:
    import onnx
    import onnxruntime as ort
except ImportError:
    onnx = None
    ort = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def export_to_onnx(
    model_path: Union[str, Path],
    output_path: Union[str, Path],
    imgsz: int = 640,
    simplify: bool = True,
    opset: int = 18,
) -> Dict[str, Any]:
    """Exports a trained YOLOv8 `.pt` checkpoint to ONNX and verifies it.

    Uses a temporary copy of the checkpoint during Ultralytics export so the
    original weights directory (e.g., `artifacts/training/baseline-10ep/weights/`)
    is never modified.
    """
    src_path = Path(model_path)
    if not src_path.exists() or not src_path.is_file():
        raise FileNotFoundError(f"Source PyTorch checkpoint not found: {src_path}")

    if YOLO is None:
        raise ImportError("Ultralytics is required for ONNX export. Run 'pip install ultralytics'.")
    if onnx is None or ort is None:
        raise ImportError("onnx and onnxruntime are required. Run 'pip install onnx onnxruntime onnxslim'.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ensure_yolo_config_dir()

    logger.info(f"Exporting {src_path} to ONNX (imgsz={imgsz}, opset={opset}, simplify={simplify})...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_pt = Path(tmp_dir) / src_path.name
        shutil.copy2(src_path, tmp_pt)

        model = YOLO(str(tmp_pt))
        exported = Path(
            model.export(
                format="onnx",
                imgsz=imgsz,
                simplify=simplify,
                opset=opset,
                device="cpu",
            )
        )
        if not exported.exists():
            raise RuntimeError(f"ONNX export failed; output file not generated at {exported}")
        shutil.move(str(exported), str(out_path))

    # Validate ONNX graph and verify ONNX Runtime CPU session loading
    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])

    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]
    size_bytes = out_path.stat().st_size

    logger.info(f"Verified ONNX model saved to {out_path} ({size_bytes / (1024 * 1024):.2f} MB)")
    return {
        "source_model": str(src_path),
        "onnx_path": str(out_path),
        "file_size_bytes": size_bytes,
        "file_size_mb": round(size_bytes / (1024 * 1024), 2),
        "input_name": input_meta.name,
        "input_shape": list(input_meta.shape),
        "output_name": output_meta.name,
        "output_shape": list(output_meta.shape),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AquaGuard AI - Export YOLOv8 checkpoint to ONNX")
    parser.add_argument(
        "--model",
        type=str,
        default="artifacts/training/baseline-10ep/weights/best.pt",
        help="Path to trained PyTorch checkpoint (.pt)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/training/onnx/best.onnx",
        help="Destination path for exported ONNX model (.onnx)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Square export input size")
    parser.add_argument("--no-simplify", action="store_true", help="Disable onnxslim simplification")
    parser.add_argument("--opset", type=int, default=18, help="ONNX opset version")
    args = parser.parse_args()

    try:
        info = export_to_onnx(
            model_path=args.model,
            output_path=args.output,
            imgsz=args.imgsz,
            simplify=not args.no_simplify,
            opset=args.opset,
        )
        print(info)
    except Exception as exc:
        logger.error(f"ONNX export failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
