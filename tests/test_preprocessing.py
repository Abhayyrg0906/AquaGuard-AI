"""Unit tests for ml_pipeline.preprocessing (Module 1)."""

import os
import tempfile
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from ml_pipeline.preprocessing import (
    PreprocessingConfig,
    validate_image_file,
    extract_image_metadata,
    apply_clahe_enhancement,
    resize_with_aspect_ratio,
    preprocess_image,
    preprocess_file,
)


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


@pytest.fixture
def sample_image_path(temp_dir):
    img_path = temp_dir / "test_sample.jpg"
    img = Image.new("RGB", (200, 100), color=(50, 120, 200))
    img.save(img_path)
    return img_path


def test_validate_image_file_valid(sample_image_path):
    is_valid, err, path = validate_image_file(sample_image_path)
    assert is_valid is True
    assert err is None
    assert path == sample_image_path


def test_validate_image_file_missing(temp_dir):
    non_existent = temp_dir / "does_not_exist.jpg"
    is_valid, err, _ = validate_image_file(non_existent)
    assert is_valid is False
    assert "does not exist" in err.lower()


def test_validate_image_file_unsupported_extension(temp_dir):
    txt_file = temp_dir / "document.txt"
    txt_file.write_text("not an image")
    is_valid, err, _ = validate_image_file(txt_file)
    assert is_valid is False
    assert "unsupported" in err.lower()


def test_validate_image_file_corrupt(temp_dir):
    corrupt_file = temp_dir / "broken.png"
    corrupt_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00corrupted_data_here")
    is_valid, err, _ = validate_image_file(corrupt_file)
    assert is_valid is False
    assert "corrupt" in err.lower() or "unreadable" in err.lower()


def test_validate_image_file_none():
    is_valid, err, _ = validate_image_file(None)
    assert is_valid is False
    assert "none" in err.lower()


def test_extract_metadata_from_file(sample_image_path):
    meta = extract_image_metadata(sample_image_path)
    assert meta["is_valid"] is True
    assert meta["width"] == 200
    assert meta["height"] == 100
    assert meta["channels"] == 3
    assert meta["aspect_ratio"] == 2.0
    assert meta["file_size_bytes"] is not None
    assert meta["file_size_bytes"] > 0
    assert meta["file_size_kb"] is not None


def test_extract_metadata_from_pil():
    img = Image.new("RGBA", (150, 75), color=(255, 0, 0, 128))
    meta = extract_image_metadata(img)
    assert meta["is_valid"] is True
    assert meta["width"] == 150
    assert meta["height"] == 75
    assert meta["channels"] == 4
    assert meta["aspect_ratio"] == 2.0


def test_extract_metadata_from_numpy():
    arr = np.zeros((80, 120, 3), dtype=np.uint8)
    meta = extract_image_metadata(arr)
    assert meta["is_valid"] is True
    assert meta["width"] == 120
    assert meta["height"] == 80
    assert meta["channels"] == 3
    assert meta["aspect_ratio"] == 1.5


def test_extract_metadata_invalid_type():
    meta = extract_image_metadata(12345)  # type: ignore
    assert meta["is_valid"] is False
    assert "unsupported" in meta["error"].lower()


def test_resize_with_aspect_ratio():
    img = Image.new("RGB", (200, 100), color=(100, 100, 100))
    resized = resize_with_aspect_ratio(img, target_size=(100, 100), preserve_aspect_ratio=True)
    assert resized.size == (100, 100)

    # Without preservation
    resized_stretch = resize_with_aspect_ratio(img, target_size=(64, 64), preserve_aspect_ratio=False)
    assert resized_stretch.size == (64, 64)


def test_clahe_enhancement():
    img = Image.new("RGB", (100, 100), color=(128, 128, 128))
    enhanced = apply_clahe_enhancement(img, clip_limit=2.0)
    assert isinstance(enhanced, Image.Image)
    assert enhanced.size == (100, 100)


def test_preprocess_image_full_pipeline(sample_image_path, temp_dir):
    config = PreprocessingConfig(
        target_size=(320, 320),
        preserve_aspect_ratio=True,
        brightness_factor=1.1,
        contrast_factor=1.2,
        clahe=True,
        denoise=True,
        sharpen=True
    )
    out_path = temp_dir / "processed.jpg"
    result = preprocess_image(sample_image_path, config=config, output_path=out_path)

    assert result["status"] == "success"
    assert result["original_metadata"]["width"] == 200
    assert result["processed_metadata"]["width"] == 320
    assert result["processed_metadata"]["height"] == 320
    assert len(result["applied_operations"]) > 0
    assert out_path.exists()


def test_preprocess_image_error_handling(temp_dir):
    missing_file = temp_dir / "not_there.png"
    result = preprocess_image(missing_file)
    assert result["status"] == "error"
    assert result["image"] is None


def test_preprocess_file_helper(sample_image_path, temp_dir):
    out_file = temp_dir / "out.jpg"
    res = preprocess_file(sample_image_path, output_path=out_file)
    assert res["status"] == "success"
    assert out_file.exists()
