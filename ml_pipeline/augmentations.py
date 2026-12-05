"""AquaGuard AI - Phase 3: Conservative Underwater Image Augmentation.

Provides domain-specific underwater photometric and physical degradations
(brightness/contrast shifts, HSV variation, mild defocus blur, green-blue water
color cast, and conservative turbidity/haze blending) plus Ultralytics training
hyperparameter presets designed to improve recall without obscuring small debris.
"""

import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class UnderwaterAugmentationConfig:
    """Conservative configuration for underwater plastic waste augmentations."""

    seed: int = 42
    brightness_range: Tuple[float, float] = (0.85, 1.15)
    contrast_range: Tuple[float, float] = (0.85, 1.15)
    saturation_range: Tuple[float, float] = (0.80, 1.25)
    hue_shift_limit: int = 8  # OpenCV Hue scale [0, 179]
    blur_prob: float = 0.25
    blur_kernel: int = 3
    color_cast_prob: float = 0.40
    color_cast_strength_range: Tuple[float, float] = (0.05, 0.15)
    turbidity_prob: float = 0.35
    turbidity_alpha_range: Tuple[float, float] = (0.05, 0.18)


def adjust_brightness_contrast(
    img_bgr: np.ndarray,
    brightness_factor: float = 1.0,
    contrast_factor: float = 1.0,
) -> np.ndarray:
    """Applies linear contrast around mean luminance and multiplicative brightness."""
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Input image array is empty or None.")
    arr = img_bgr.astype(np.float32)
    arr = (arr - 127.5) * contrast_factor + 127.5
    arr = arr * brightness_factor
    return np.clip(arr, 0, 255).astype(np.uint8)


def adjust_hsv(
    img_bgr: np.ndarray,
    hue_shift: int = 0,
    saturation_scale: float = 1.0,
    value_scale: float = 1.0,
) -> np.ndarray:
    """Applies conservative HSV color-space variations on a BGR image."""
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Input image array is empty or None.")
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation_scale, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * value_scale, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def apply_mild_blur(img_bgr: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Applies mild Gaussian blur to simulate underwater motion/defocus."""
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Input image array is empty or None.")
    k = max(3, int(kernel_size) | 1)
    return cv2.GaussianBlur(img_bgr, (k, k), 0)


def apply_underwater_color_cast(
    img_bgr: np.ndarray,
    strength: float = 0.10,
    tint_bgr: Tuple[int, int, int] = (105, 115, 55),
) -> np.ndarray:
    """Applies subtle aquatic green-blue tinting without destroying object contrast."""
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Input image array is empty or None.")
    alpha = float(np.clip(strength, 0.0, 0.35))
    tint = np.full_like(img_bgr, tint_bgr, dtype=np.float32)
    blended = img_bgr.astype(np.float32) * (1.0 - alpha) + tint * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def apply_turbidity_simulation(
    img_bgr: np.ndarray,
    alpha: float = 0.12,
    haze_bgr: Tuple[int, int, int] = (85, 105, 78),
) -> np.ndarray:
    """Simulates conservative suspended-sediment turbidity / light attenuation."""
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Input image array is empty or None.")
    clamped_alpha = float(np.clip(alpha, 0.0, 0.30))
    veil = np.full_like(img_bgr, haze_bgr, dtype=np.float32)
    out = img_bgr.astype(np.float32) * (1.0 - clamped_alpha) + veil * clamped_alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def augment_underwater_image(
    img_bgr: np.ndarray,
    config: Optional[UnderwaterAugmentationConfig] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Applies a stochastic, conservative underwater augmentation pipeline."""
    if config is None:
        config = UnderwaterAugmentationConfig()
    if rng is None:
        rng = np.random.default_rng(config.seed)

    out = img_bgr.copy()
    applied: List[str] = []

    b_factor = float(rng.uniform(*config.brightness_range))
    c_factor = float(rng.uniform(*config.contrast_range))
    out = adjust_brightness_contrast(out, brightness_factor=b_factor, contrast_factor=c_factor)
    applied.append(f"brightness_contrast({b_factor:.2f},{c_factor:.2f})")

    h_shift = int(rng.integers(-config.hue_shift_limit, config.hue_shift_limit + 1))
    s_scale = float(rng.uniform(*config.saturation_range))
    out = adjust_hsv(out, hue_shift=h_shift, saturation_scale=s_scale, value_scale=1.0)
    applied.append(f"hsv(h={h_shift},s={s_scale:.2f})")

    if float(rng.random()) < config.color_cast_prob:
        cast_strength = float(rng.uniform(*config.color_cast_strength_range))
        out = apply_underwater_color_cast(out, strength=cast_strength)
        applied.append(f"color_cast({cast_strength:.2f})")

    if float(rng.random()) < config.turbidity_prob:
        turb_alpha = float(rng.uniform(*config.turbidity_alpha_range))
        out = apply_turbidity_simulation(out, alpha=turb_alpha)
        applied.append(f"turbidity({turb_alpha:.2f})")

    if float(rng.random()) < config.blur_prob:
        out = apply_mild_blur(out, kernel_size=config.blur_kernel)
        applied.append(f"blur(k={config.blur_kernel})")

    return out, {
        "config": asdict(config),
        "applied_transforms": applied,
    }


def get_ultralytics_underwater_hparams() -> Dict[str, Any]:
    """Returns conservative Ultralytics training augmentation hyperparameters.

    - `close_mosaic=5` enables mosaic augmentation during early/mid epochs
      (crucial because default `close_mosaic=10` disables mosaic completely on 10-epoch runs).
    - `hsv_h=0.02`, `hsv_s=0.5`, `hsv_v=0.4` simulate realistic aquatic tint/lighting.
    - `cos_lr=True` smooths learning rate decay for better recall convergence.
    """
    return {
        "hsv_h": 0.02,
        "hsv_s": 0.5,
        "hsv_v": 0.4,
        "mosaic": 0.8,
        "close_mosaic": 5,
        "cos_lr": True,
        "scale": 0.5,
        "translate": 0.1,
        "fliplr": 0.5,
        "mixup": 0.0,
    }
