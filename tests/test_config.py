"""Unit tests for ml_pipeline.config (Phase 1 environment & YOLO_CONFIG_DIR)."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from ml_pipeline.config import (
    BASE_DIR,
    DEFAULT_YOLO_CONFIG_DIR,
    configure_environment,
    ensure_yolo_config_dir,
    get_dataset_config,
    get_runtime_config,
    load_project_env,
    resolve_yolo_config_dir,
)


def test_resolve_yolo_config_dir_default(monkeypatch):
    monkeypatch.delenv("YOLO_CONFIG_DIR", raising=False)
    resolved = resolve_yolo_config_dir()
    assert resolved == DEFAULT_YOLO_CONFIG_DIR
    assert resolved.is_absolute()


def test_resolve_yolo_config_dir_relative_resolves_from_base_dir(monkeypatch):
    monkeypatch.setenv("YOLO_CONFIG_DIR", "./.custom_yolo")
    resolved = resolve_yolo_config_dir()
    assert resolved == (BASE_DIR / ".custom_yolo").resolve()


def test_ensure_yolo_config_dir_creates_directory(tmp_path, monkeypatch):
    target_dir = tmp_path / "nested" / "yolo_cfg"
    assert not target_dir.exists()

    monkeypatch.setenv("YOLO_CONFIG_DIR", str(target_dir))
    created = ensure_yolo_config_dir()

    assert created == target_dir.resolve()
    assert created.exists()
    assert created.is_dir()
    assert os.environ["YOLO_CONFIG_DIR"] == str(created)


def test_load_project_env_custom_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env.test"
    custom_yolo_dir = tmp_path / "local_ultralytics"
    env_file.write_text(
        f"YOLO_CONFIG_DIR={custom_yolo_dir.as_posix()}\nDEVICE=cpu\nAPI_PORT=8123\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("YOLO_CONFIG_DIR", raising=False)
    monkeypatch.delenv("API_PORT", raising=False)

    loaded = load_project_env(env_file, override=True)
    assert loaded is True

    cfg = configure_environment(env_file, override=True)
    assert Path(cfg["yolo_config_dir"]) == custom_yolo_dir.resolve()
    assert custom_yolo_dir.exists()
    assert cfg["device"] == "cpu"
    assert cfg["api_port"] == 8123


def test_env_example_contains_yolo_config_dir_and_no_user_paths():
    env_example = BASE_DIR / ".env.example"
    assert env_example.exists()
    content = env_example.read_text(encoding="utf-8")
    assert "YOLO_CONFIG_DIR=./.ultralytics" in content
    assert "C:\\Users\\" not in content
    assert "/home/" not in content


def test_get_runtime_config_and_dataset_config_keys():
    runtime_cfg = get_runtime_config()
    assert "yolo_config_dir" in runtime_cfg
    assert "device" in runtime_cfg
    assert "api_host" in runtime_cfg
    assert "api_port" in runtime_cfg
    assert "default_confidence_threshold" in runtime_cfg

    ds_cfg = get_dataset_config()
    assert "dataset_root" in ds_cfg
    assert "report_json_path" in ds_cfg
    assert "report_md_path" in ds_cfg


def test_ultralytics_uses_project_local_config_dir():
    import ultralytics.utils as u_utils

    yolo_dir = resolve_yolo_config_dir()
    assert str(yolo_dir).lower() in str(u_utils.USER_CONFIG_DIR).lower()
    assert "appdata\\roaming\\ultralytics" not in str(u_utils.USER_CONFIG_DIR).lower()
