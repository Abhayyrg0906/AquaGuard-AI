"""AquaGuard AI — Phase 4: Reproducible Underwater Image Robustness Transformations.

Applies controlled, pixel-only OpenCV/NumPy image perturbations at multiple
documented severity levels while preserving exact geometric dimensions
(H x W x C, uint8 BGR) so ground-truth bounding boxes remain strictly valid.

Important caveat:
Synthetic pixel transformations approximate common underwater degradation modes
(low light, glare, turbidity haze, color shift, blur, sensor noise) for
controlled stress testing; they do not capture real 3D wave caustics,
suspended particulate geometry, or refractive optics.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

ROBUSTNESS_SPECS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "reduced_brightness": {
        "mild": {"scale": 0.65},
        "severe": {"scale": 0.40},
    },
    "increased_brightness": {
        "mild": {"scale": 1.30},
        "severe": {"scale": 1.60},
    },
    "reduced_contrast": {
        "mild": {"alpha": 0.60},
        "severe": {"alpha": 0.35},
    },
    "gaussian_noise": {
        "mild": {"sigma": 12.0},
        "severe": {"sigma": 26.0},
    },
    "motion_blur": {
        "mild": {"kernel_size": 5},
        "severe": {"kernel_size": 11},
    },
    "gaussian_blur": {
        "mild": {"kernel_size": 5, "sigma": 1.2},
        "severe": {"kernel_size": 9, "sigma": 2.6},
    },
    "color_distortion": {
        # Simulates selective red-channel attenuation & green-blue cast in BGR order
        "mild": {"bgr_gains": [1.08, 1.05, 0.72]},
        "severe": {"bgr_gains": [1.15, 1.10, 0.48]},
    },
    "haze": {
        # Atmospheric veil / underwater scattering color in BGR
        "mild": {"veil_alpha": 0.25, "veil_bgr": [195, 190, 160]},
        "severe": {"veil_alpha": 0.48, "veil_bgr": [195, 190, 160]},
    },
}


def list_robustness_conditions(severities: Tuple[str, ...] = ("mild", "severe")) -> List[Tuple[str, str]]:
    """Returns ordered list of (transform_name, severity) pairs."""
    pairs: List[Tuple[str, str]] = []
    for name in ROBUSTNESS_SPECS:
        for sev in severities:
            if sev in ROBUSTNESS_SPECS[name]:
                pairs.append((name, sev))
    return pairs


def apply_underwater_transform(
    image_bgr: np.ndarray,
    transform_name: str,
    severity: str = "mild",
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Applies a pixel-only transformation preserving (H, W, C) and uint8 dtype.
    Returns (transformed_bgr, recorded_params).
    """
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        raise ValueError("Input image must be a non-empty BGR numpy array.")
    if transform_name == "clean":
        return image_bgr.copy(), {"transform": "clean", "severity": "none", "seed": int(seed)}
    if transform_name not in ROBUSTNESS_SPECS:
        raise ValueError(f"Unsupported transform '{transform_name}'. Valid: {sorted(ROBUSTNESS_SPECS)}")
    if severity not in ROBUSTNESS_SPECS[transform_name]:
        raise ValueError(f"Unsupported severity '{severity}' for '{transform_name}'.")

    params = dict(ROBUSTNESS_SPECS[transform_name][severity])
    img_f = image_bgr.astype(np.float32)

    if transform_name in ("reduced_brightness", "increased_brightness"):
        scale = float(params["scale"])
        out_f = np.clip(img_f * scale, 0.0, 255.0)
    elif transform_name == "reduced_contrast":
        alpha = float(params["alpha"])
        mean_bgr = img_f.mean(axis=(0, 1), keepdims=True)
        out_f = np.clip(mean_bgr + alpha * (img_f - mean_bgr), 0.0, 255.0)
    elif transform_name == "gaussian_noise":
        sigma = float(params["sigma"])
        rng = np.random.default_rng(int(seed))
        noise = rng.normal(loc=0.0, scale=sigma, size=img_f.shape).astype(np.float32)
        out_f = np.clip(img_f + noise, 0.0, 255.0)
    elif transform_name == "motion_blur":
        k = int(params["kernel_size"])
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / float(k)
        out_f = cv2.filter2D(image_bgr, -1, kernel).astype(np.float32)
    elif transform_name == "gaussian_blur":
        k = int(params["kernel_size"])
        sigma = float(params["sigma"])
        out_f = cv2.GaussianBlur(image_bgr, (k, k), sigmaX=sigma, sigmaY=sigma).astype(np.float32)
    elif transform_name == "color_distortion":
        gains = np.asarray(params["bgr_gains"], dtype=np.float32).reshape(1, 1, 3)
        out_f = np.clip(img_f * gains, 0.0, 255.0)
    elif transform_name == "haze":
        alpha = float(params["veil_alpha"])
        veil = np.asarray(params["veil_bgr"], dtype=np.float32).reshape(1, 1, 3)
        out_f = np.clip((1.0 - alpha) * img_f + alpha * veil, 0.0, 255.0)
    else:
        raise ValueError(f"Unhandled transform '{transform_name}'.")

    out_uint8 = np.clip(np.rint(out_f), 0, 255).astype(np.uint8)
    record = {
        "transform": transform_name,
        "severity": severity,
        "seed": int(seed),
        **params,
    }
    return out_uint8, record
