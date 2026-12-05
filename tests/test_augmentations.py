"""Unit tests for ml_pipeline.augmentations (Phase 3 underwater augmentations)."""

import numpy as np
import pytest

from ml_pipeline.augmentations import (
    UnderwaterAugmentationConfig,
    adjust_brightness_contrast,
    adjust_hsv,
    apply_mild_blur,
    apply_turbidity_simulation,
    apply_underwater_color_cast,
    augment_underwater_image,
    get_ultralytics_underwater_hparams,
)


@pytest.fixture
def sample_bgr():
    rng = np.random.default_rng(7)
    return rng.integers(30, 220, size=(120, 160, 3), dtype=np.uint8)


def test_brightness_contrast_preserves_shape_and_dtype(sample_bgr):
    out = adjust_brightness_contrast(sample_bgr, brightness_factor=1.1, contrast_factor=1.15)
    assert out.shape == sample_bgr.shape
    assert out.dtype == np.uint8


def test_adjust_hsv_preserves_shape(sample_bgr):
    out = adjust_hsv(sample_bgr, hue_shift=5, saturation_scale=1.1, value_scale=0.95)
    assert out.shape == sample_bgr.shape
    assert out.dtype == np.uint8


def test_mild_blur_and_color_cast_and_turbidity(sample_bgr):
    blurred = apply_mild_blur(sample_bgr, kernel_size=3)
    tinted = apply_underwater_color_cast(sample_bgr, strength=0.12)
    turbid = apply_turbidity_simulation(sample_bgr, alpha=0.15)
    for arr in (blurred, tinted, turbid):
        assert arr.shape == sample_bgr.shape
        assert arr.dtype == np.uint8


def test_augment_underwater_image_is_deterministic_with_seed(sample_bgr):
    cfg = UnderwaterAugmentationConfig(seed=42)
    out1, meta1 = augment_underwater_image(sample_bgr, config=cfg)
    out2, meta2 = augment_underwater_image(sample_bgr, config=cfg)
    assert np.array_equal(out1, out2)
    assert meta1["applied_transforms"] == meta2["applied_transforms"]


def test_empty_array_raises():
    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        adjust_brightness_contrast(empty)
    with pytest.raises(ValueError):
        apply_turbidity_simulation(empty)


def test_get_ultralytics_underwater_hparams_is_conservative():
    hp = get_ultralytics_underwater_hparams()
    assert 0.0 < hp["hsv_h"] <= 0.05
    assert 0.0 < hp["hsv_s"] <= 0.7
    assert hp["close_mosaic"] == 5
    assert hp["mixup"] == 0.0
