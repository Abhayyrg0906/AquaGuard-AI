"""AquaGuard AI - Module 1: Water Body Image Acquisition and Preprocessing.

Provides modular image validation, metadata extraction, and conservative aquatic
image preprocessing utilities (resizing, aspect ratio preservation, contrast, CLAHE,
denoising, and sharpening).
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Union, Tuple, Optional, Dict, Any, List

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

# Configure logger
logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class PreprocessingConfig:
    """Configuration dataclass for reproducible image preprocessing."""
    target_size: Optional[Tuple[int, int]] = None  # (width, height)
    preserve_aspect_ratio: bool = True
    padding_color: Tuple[int, int, int] = (0, 0, 0)
    brightness_factor: float = 1.0  # 1.0 = neutral
    contrast_factor: float = 1.0   # 1.0 = neutral
    denoise: bool = False
    denoise_radius: int = 1        # MedianFilter radius or Gaussian radius
    sharpen: bool = False
    sharpen_factor: float = 1.5
    clahe: bool = False            # Conservative Contrast Limited Adaptive Histogram Equalization
    clahe_clip_limit: float = 2.0
    clahe_grid_size: Tuple[int, int] = (8, 8)
    to_rgb: bool = True


def validate_image_file(source: Union[str, Path]) -> Tuple[bool, Optional[str], Optional[Path]]:
    """
    Validates an image file by checking existence, supported extension, and readability.

    Returns:
        (is_valid, error_message, resolved_path)
    """
    if source is None:
        return False, "Image source is None.", None

    path = Path(source)
    if not path.exists():
        return False, f"Image file does not exist: {path}", path

    if not path.is_file():
        return False, f"Image path is not a file: {path}", path

    ext = path.suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        return False, f"Unsupported image format '{ext}'. Supported formats: {sorted(list(SUPPORTED_IMAGE_EXTENSIONS))}", path

    try:
        with Image.open(path) as img:
            img.verify()
        # Test opening again for header integrity
        with Image.open(path) as img:
            img.load()
        return True, None, path
    except Exception as e:
        return False, f"Corrupted or unreadable image at {path}: {str(e)}", path


def extract_image_metadata(source: Union[str, Path, np.ndarray, Image.Image]) -> Dict[str, Any]:
    """
    Extracts structural metadata from an image source.

    Returns:
        Dictionary containing width, height, channels, format, file_size_bytes, etc.
    """
    metadata: Dict[str, Any] = {
        "width": 0,
        "height": 0,
        "channels": 3,
        "format": "UNKNOWN",
        "mode": "RGB",
        "file_size_bytes": None,
        "file_size_kb": None,
        "aspect_ratio": 1.0,
        "source": "memory",
        "is_valid": True,
        "error": None
    }

    if isinstance(source, (str, Path)):
        p = Path(source)
        metadata["source"] = str(p)
        if p.exists() and p.is_file():
            size_bytes = p.stat().st_size
            metadata["file_size_bytes"] = size_bytes
            metadata["file_size_kb"] = round(size_bytes / 1024.0, 2)
            metadata["format"] = p.suffix.upper().lstrip(".")

        is_valid, err, _ = validate_image_file(p)
        if not is_valid:
            metadata["is_valid"] = False
            metadata["error"] = err
            return metadata

        try:
            with Image.open(p) as img:
                metadata["width"] = img.width
                metadata["height"] = img.height
                metadata["mode"] = img.mode
                metadata["channels"] = len(img.getbands())
                metadata["format"] = img.format or metadata["format"]
                if img.height > 0:
                    metadata["aspect_ratio"] = round(img.width / img.height, 4)
        except Exception as e:
            metadata["is_valid"] = False
            metadata["error"] = str(e)

    elif isinstance(source, Image.Image):
        metadata["width"] = source.width
        metadata["height"] = source.height
        metadata["mode"] = source.mode
        metadata["channels"] = len(source.getbands())
        metadata["format"] = source.format or "PIL"
        if source.height > 0:
            metadata["aspect_ratio"] = round(source.width / source.height, 4)

    elif isinstance(source, np.ndarray):
        if source.size == 0 or len(source.shape) < 2:
            metadata["is_valid"] = False
            metadata["error"] = "Empty or invalid numpy array shape"
            return metadata
        metadata["height"] = int(source.shape[0])
        metadata["width"] = int(source.shape[1])
        metadata["channels"] = int(source.shape[2]) if len(source.shape) > 2 else 1
        metadata["format"] = "NUMPY"
        metadata["mode"] = "RGB" if metadata["channels"] == 3 else "L"
        if metadata["height"] > 0:
            metadata["aspect_ratio"] = round(metadata["width"] / metadata["height"], 4)
    else:
        metadata["is_valid"] = False
        metadata["error"] = f"Unsupported source type: {type(source)}"

    return metadata


def apply_clahe_enhancement(image_pil: Image.Image, clip_limit: float = 2.0, grid_size: Tuple[int, int] = (8, 8)) -> Image.Image:
    """
    Applies conservative Contrast Limited Adaptive Histogram Equalization (CLAHE)
    to improve visibility in aquatic environments with low contrast or water reflections.
    """
    try:
        import cv2
        img_np = np.array(image_pil)
        if len(img_np.shape) == 2:  # Grayscale
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
            enhanced = clahe.apply(img_np)
            return Image.fromarray(enhanced)
        elif len(img_np.shape) == 3 and img_np.shape[2] >= 3:
            # Convert RGB to LAB color space to apply CLAHE only to luminance channel L
            lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
            cl = clahe.apply(l_channel)
            merged = cv2.merge((cl, a_channel, b_channel))
            enhanced_rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
            return Image.fromarray(enhanced_rgb)
    except ImportError:
        # Fallback using PIL autocontrast if cv2 is not available
        logger.warning("OpenCV not available for CLAHE. Falling back to PIL autocontrast.")
        return ImageOps.autocontrast(image_pil, cutoff=1)
    except Exception as e:
        logger.warning(f"CLAHE enhancement failed, returning original image: {e}")
    return image_pil


def resize_with_aspect_ratio(
    image: Image.Image,
    target_size: Tuple[int, int],
    preserve_aspect_ratio: bool = True,
    padding_color: Tuple[int, int, int] = (0, 0, 0)
) -> Image.Image:
    """Resizes an image with optional letterboxing/padding to preserve aspect ratio."""
    target_w, target_h = target_size
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"Target dimensions must be positive, got {target_size}")

    if not preserve_aspect_ratio:
        return image.resize((target_w, target_h), Image.Resampling.BILINEAR)

    # Compute aspect-preserving scale factor
    src_w, src_h = image.size
    if src_w == 0 or src_h == 0:
        return image

    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)

    # Pad onto canvas
    canvas = Image.new("RGB", (target_w, target_h), color=padding_color)
    paste_x = (target_w - new_w) // 2
    paste_y = (target_h - new_h) // 2
    canvas.paste(resized, (paste_x, paste_y))
    return canvas


def preprocess_image(
    source: Union[str, Path, np.ndarray, Image.Image],
    config: Optional[PreprocessingConfig] = None,
    output_path: Optional[Union[str, Path]] = None
) -> Dict[str, Any]:
    """
    Executes modular preprocessing on an input image according to config.

    Returns structured dictionary containing:
        - status: "success" or "error"
        - original_metadata: Dict[str, Any]
        - processed_metadata: Dict[str, Any]
        - applied_operations: List[str]
        - output_path: Optional[str]
        - image: Optional[Image.Image]
        - message: str
    """
    if config is None:
        config = PreprocessingConfig()

    orig_meta = extract_image_metadata(source)
    if not orig_meta.get("is_valid", False):
        return {
            "status": "error",
            "original_metadata": orig_meta,
            "processed_metadata": None,
            "applied_operations": [],
            "output_path": None,
            "image": None,
            "message": orig_meta.get("error", "Invalid input image.")
        }

    applied_ops: List[str] = []

    # 1. Load image to PIL
    try:
        if isinstance(source, (str, Path)):
            img = Image.open(source)
        elif isinstance(source, Image.Image):
            img = source.copy()
        elif isinstance(source, np.ndarray):
            img = Image.fromarray(source)
        else:
            raise ValueError(f"Unsupported source type: {type(source)}")

        # Convert to RGB if configured
        if config.to_rgb and img.mode != "RGB":
            img = img.convert("RGB")
            applied_ops.append("convert_rgb")
        elif img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
            applied_ops.append("convert_rgb")

        # 2. Conservative Water-Environment Enhancement (CLAHE)
        if config.clahe:
            img = apply_clahe_enhancement(
                img,
                clip_limit=config.clahe_clip_limit,
                grid_size=config.clahe_grid_size
            )
            applied_ops.append(f"clahe(clip={config.clahe_clip_limit})")

        # 3. Brightness Adjustment
        if abs(config.brightness_factor - 1.0) > 1e-4:
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(config.brightness_factor)
            applied_ops.append(f"brightness({config.brightness_factor})")

        # 4. Contrast Adjustment
        if abs(config.contrast_factor - 1.0) > 1e-4:
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(config.contrast_factor)
            applied_ops.append(f"contrast({config.contrast_factor})")

        # 5. Denoising
        if config.denoise:
            radius = max(1, int(config.denoise_radius))
            # MedianFilter is conservative and edge-preserving for aquatic debris
            img = img.filter(ImageFilter.MedianFilter(size=radius * 2 + 1))
            applied_ops.append(f"denoise_median(radius={radius})")

        # 6. Sharpening
        if config.sharpen:
            enhancer = ImageEnhance.Sharpness(img)
            img = enhancer.enhance(config.sharpen_factor)
            applied_ops.append(f"sharpen({config.sharpen_factor})")

        # 7. Resizing
        if config.target_size is not None:
            img = resize_with_aspect_ratio(
                img,
                target_size=config.target_size,
                preserve_aspect_ratio=config.preserve_aspect_ratio,
                padding_color=config.padding_color
            )
            applied_ops.append(
                f"resize({config.target_size[0]}x{config.target_size[1]}, preserve_aspect={config.preserve_aspect_ratio})"
            )

        # 8. Save if output_path is provided
        saved_path_str: Optional[str] = None
        if output_path:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            img.save(out_p)
            saved_path_str = str(out_p.resolve()).replace("\\", "/")
            applied_ops.append(f"saved_to({out_p.name})")

        processed_meta = extract_image_metadata(img)
        if saved_path_str:
            processed_meta["source"] = saved_path_str

        return {
            "status": "success",
            "original_metadata": orig_meta,
            "processed_metadata": processed_meta,
            "applied_operations": applied_ops,
            "output_path": saved_path_str,
            "image": img,
            "message": f"Successfully applied {len(applied_ops)} preprocessing operations."
        }

    except Exception as e:
        logger.exception("Error during image preprocessing")
        return {
            "status": "error",
            "original_metadata": orig_meta,
            "processed_metadata": None,
            "applied_operations": applied_ops,
            "output_path": None,
            "image": None,
            "message": f"Preprocessing failed: {str(e)}"
        }


def preprocess_file(
    source_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    config: Optional[PreprocessingConfig] = None
) -> Dict[str, Any]:
    """Convenience helper to preprocess an image file from disk and optionally save."""
    return preprocess_image(source=source_path, config=config, output_path=output_path)


def main():
    parser = argparse.ArgumentParser(
        description="AquaGuard AI - Module 1: Water Body Image Preprocessing CLI"
    )
    parser.add_argument("--source", type=str, required=True, help="Path to input image file")
    parser.add_argument("--output", type=str, default=None, help="Path to save preprocessed output image")
    parser.add_argument("--resize", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), default=None, help="Target dimensions (width height)")
    parser.add_argument("--no-preserve-aspect", action="store_true", help="Disable aspect-ratio preservation during resize")
    parser.add_argument("--brightness", type=float, default=1.0, help="Brightness multiplier (1.0 = neutral)")
    parser.add_argument("--contrast", type=float, default=1.0, help="Contrast multiplier (1.0 = neutral)")
    parser.add_argument("--denoise", action="store_true", help="Apply edge-preserving median denoising")
    parser.add_argument("--sharpen", action="store_true", help="Apply unsharp sharpening")
    parser.add_argument("--clahe", action="store_true", help="Apply aquatic CLAHE contrast equalization")
    parser.add_argument("--clahe-clip", type=float, default=2.0, help="CLAHE clip limit")

    args = parser.parse_args()

    config = PreprocessingConfig(
        target_size=tuple(args.resize) if args.resize else None,
        preserve_aspect_ratio=not args.no_preserve_aspect,
        brightness_factor=args.brightness,
        contrast_factor=args.contrast,
        denoise=args.denoise,
        sharpen=args.sharpen,
        clahe=args.clahe,
        clahe_clip_limit=args.clahe_clip
    )

    result = preprocess_image(args.source, config=config, output_path=args.output)
    if result["status"] == "success":
        print("=== Preprocessing Succeeded ===")
        print(f"Source: {args.source}")
        print(f"Applied Operations: {result['applied_operations']}")
        print(f"Output Dimensions: {result['processed_metadata']['width']}x{result['processed_metadata']['height']}")
        if result["output_path"]:
            print(f"Saved Output: {result['output_path']}")
        print("================================")
    else:
        print(f"Preprocessing Failed: {result['message']}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
