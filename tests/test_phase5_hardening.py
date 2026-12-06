"""Phase 5 Production Deployment & Hardening test suite for AquaGuard AI."""

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from ml_pipeline import inference as inference_mod
from ml_pipeline.config import get_runtime_config
from ml_pipeline.security import (
    UploadTooLargeError,
    active_upload_guard,
    check_magic_bytes,
    cleanup_stale_uploads,
    resolve_safe_sample_path,
    sanitize_filename,
    save_and_validate_upload,
    to_public_relative_path,
)


@pytest.fixture
def client():
    return TestClient(app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# 1. Filename sanitization, magic-byte checks & path traversal guards
# ---------------------------------------------------------------------------


def test_sanitize_filename_strips_traversal_and_unsafe_chars():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("C:\\Users\\evil\\..\\payload<script>.jpg") == "payload_script_.jpg"
    assert sanitize_filename("...///...") == "upload"
    assert sanitize_filename(None) == "upload"
    assert len(sanitize_filename("a" * 200 + ".jpg")) <= 120


def test_check_magic_bytes_valid_and_spoofed():
    assert check_magic_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF", ".jpg", "image") is True
    assert check_magic_bytes(b"\x89PNG\r\n\x1a\n\x00\x00", ".png", "image") is True
    assert check_magic_bytes(b"RIFF1234WEBP", ".webp", "image") is True
    assert check_magic_bytes(b"\x00\x00\x00\x18ftypmp42", ".mp4", "video") is True
    assert check_magic_bytes(b"RIFF1234AVI ", ".avi", "video") is True

    # Spoofed HTML/binary payloads
    assert check_magic_bytes(b"<html><script>alert(1)</script></html>", ".jpg", "image") is False
    assert check_magic_bytes(b"MZ\x90\x00", ".png", "image") is False
    assert check_magic_bytes(b"not a video file", ".mp4", "video") is False
    assert check_magic_bytes(b"", ".jpg", "image") is False


def test_save_and_validate_upload_rejects_oversized_and_cleans_up(tmp_path):
    payload = io.BytesIO(b"\xff\xd8\xff\xe0" + (b"x" * 2048))
    with pytest.raises(UploadTooLargeError):
        save_and_validate_upload(
            file_obj=payload,
            filename="../../evil.jpg",
            content_type="image/jpeg",
            dest_dir=tmp_path,
            media_kind="image",
            max_bytes=1024,
        )
    # Must clean up partial file when upload fails size check
    assert list(tmp_path.glob("*")) == []


def test_save_and_validate_upload_rejects_mime_mismatch(tmp_path):
    payload = io.BytesIO(b"\xff\xd8\xff\xe0validjpegheader")
    with pytest.raises(ValueError, match="Content-Type"):
        save_and_validate_upload(
            file_obj=payload,
            filename="image.jpg",
            content_type="text/html",
            dest_dir=tmp_path,
            media_kind="image",
            max_bytes=1024 * 1024,
        )


def test_resolve_safe_sample_path_blocks_traversal(tmp_path):
    allowed = tmp_path / "artifacts" / "samples"
    allowed.mkdir(parents=True)
    good_file = allowed / "sample.jpg"
    good_file.write_bytes(b"\xff\xd8\xff\xe0")

    secret = tmp_path / ".env"
    secret.write_text("SECRET=1", encoding="utf-8")

    assert resolve_safe_sample_path("artifacts/samples/sample.jpg", tmp_path, [allowed]) == good_file.resolve()

    with pytest.raises(PermissionError):
        resolve_safe_sample_path("../../.env", tmp_path, [allowed])

    with pytest.raises(PermissionError):
        resolve_safe_sample_path(".env", tmp_path, [allowed])


def test_to_public_relative_path_never_exposes_host_root(tmp_path):
    inside = tmp_path / "artifacts" / "training" / "best.pt"
    inside.parent.mkdir(parents=True)
    inside.write_bytes(b"pt")
    outside = Path("C:/secret/dir/weights.pt")

    assert to_public_relative_path(inside, tmp_path) == "artifacts/training/best.pt"
    assert to_public_relative_path(outside, tmp_path) == "weights.pt"


def test_cleanup_stale_uploads_removes_old_temp_only(tmp_path):
    old_file = tmp_path / "upload_old123.jpg"
    fresh_file = tmp_path / "upload_fresh123.jpg"
    regular_file = tmp_path / "annotated_keep.jpg"
    old_file.write_bytes(b"old")
    fresh_file.write_bytes(b"fresh")
    regular_file.write_bytes(b"keep")

    # Backdate old_file beyond retention window
    import os
    old_ts = old_file.stat().st_mtime - 7200
    os.utime(old_file, (old_ts, old_ts))

    removed = cleanup_stale_uploads(tmp_path, max_age_seconds=3600)
    assert removed == 1
    assert not old_file.exists()
    assert fresh_file.exists()
    assert regular_file.exists()


# ---------------------------------------------------------------------------
# 2. HTTP endpoint security validation & error-handling tests
# ---------------------------------------------------------------------------


def test_ready_probe_returns_200_and_security_headers(client):
    res = client.get("/api/v1/ready")
    assert res.status_code == 200
    data = res.json()
    assert data["ready"] is True
    assert data["status"] == "ready"
    assert data["active_model_key"] == "baseline"
    assert res.headers["X-Content-Type-Options"] == "nosniff"
    assert res.headers["X-Frame-Options"] == "SAMEORIGIN"
    assert res.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert "no-store" in res.headers["Cache-Control"]


def test_ready_probe_returns_503_when_baseline_missing(client):
    with patch("app.main.resolve_model_path", side_effect=FileNotFoundError("missing")):
        res = client.get("/api/v1/ready")
    assert res.status_code == 503
    data = res.json()
    assert data["ready"] is False
    assert data["status"] == "not_ready"


def test_no_host_paths_exposed_in_health_and_model_info(client):
    for ep in ("/api/v1/health", "/api/v1/model-info", "/api/v1/ready"):
        res = client.get(ep)
        assert res.status_code == 200
        body = res.text
        assert "C:\\" not in body
        assert "C:/" not in body
        assert "/home/" not in body
        assert "/Users/" not in body


def test_predict_image_rejects_spoofed_magic_bytes_with_400(client):
    fake_html = io.BytesIO(b"<html><body>not an image</body></html>")
    res = client.post(
        "/api/v1/predict/image",
        files={"file": ("evil.jpg", fake_html, "image/jpeg")},
    )
    assert res.status_code == 400


def test_predict_video_rejects_spoofed_magic_bytes_with_400(client):
    fake_script = io.BytesIO(b"#!/bin/bash\nrm -rf /\n")
    res = client.post(
        "/api/v1/predict/video",
        files={"file": ("clip.mp4", fake_script, "video/mp4")},
    )
    assert res.status_code == 400


def test_predict_image_rejects_empty_file_with_400(client):
    res = client.post(
        "/api/v1/predict/image",
        files={"file": ("empty.jpg", io.BytesIO(b""), "image/jpeg")},
    )
    assert res.status_code == 400


def test_predict_image_rejects_oversized_upload_with_413(client, monkeypatch):
    monkeypatch.setenv("MAX_IMAGE_UPLOAD_MB", "1")
    payload = b"\xff\xd8\xff\xe0" + (b"\x00" * (1024 * 1024 + 512))
    res = client.post(
        "/api/v1/predict/image",
        files={"file": ("huge.jpg", io.BytesIO(payload), "image/jpeg")},
    )
    assert res.status_code == 413


def test_predict_endpoints_block_sample_path_traversal_with_403(client):
    res_img = client.post("/api/v1/predict/image", data={"sample_path": "../../.env"})
    assert res_img.status_code == 403

    res_vid = client.post("/api/v1/predict/video", data={"sample_path": "../../app/main.py"})
    assert res_vid.status_code == 403


def test_unexpected_internal_error_sanitized_as_generic_500(client):
    with patch("app.main.PlasticDetector", side_effect=KeyError("secret_internal_key_C:\\path")):
        fake_img = io.BytesIO(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00`\x00`\x00\x00\xff\xdb")
        res = client.post(
            "/api/v1/predict/image",
            files={"file": ("ok.jpg", fake_img, "image/jpeg")},
        )
    assert res.status_code == 500
    assert "secret_internal_key" not in res.text
    assert "Internal server error" in res.json()["detail"]


def test_concurrency_semaphore_returns_503_when_saturated(client):
    with patch("app.main._IMAGE_SEMAPHORE") as mock_sem:
        mock_sem.acquire.return_value = False
        fake_img = io.BytesIO(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00`\x00`\x00\x00\xff\xdb")
        res = client.post(
            "/api/v1/predict/image",
            files={"file": ("ok.jpg", fake_img, "image/jpeg")},
        )
    assert res.status_code == 503


# ---------------------------------------------------------------------------
# 3. Configuration, CORS safety, production docs suppression & LRU cache
# ---------------------------------------------------------------------------


def test_runtime_config_cors_and_bounds(monkeypatch):
    monkeypatch.setenv("API_ENV", "production")
    monkeypatch.setenv("AQUAGUARD_DEBUG", "false")
    monkeypatch.setenv("API_CORS_ORIGINS", "https://aquaguard.example.com, https://demo.example.com")
    monkeypatch.setenv("MAX_IMAGE_UPLOAD_MB", "25")
    monkeypatch.setenv("MAX_VIDEO_UPLOAD_MB", "200")
    cfg = get_runtime_config()

    assert cfg["api_env"] == "production"
    assert cfg["debug"] is False
    assert cfg["cors_origins"] == ["https://aquaguard.example.com", "https://demo.example.com"]
    assert cfg["max_image_upload_bytes"] == 25 * 1024 * 1024
    assert cfg["max_video_upload_bytes"] == 200 * 1024 * 1024


def test_production_env_hides_swagger_and_disables_wildcard_cors():
    import importlib
    import os
    import app.main as main_mod

    orig_env = os.environ.get("API_ENV")
    orig_dbg = os.environ.get("AQUAGUARD_DEBUG")
    try:
        os.environ["API_ENV"] = "production"
        os.environ["AQUAGUARD_DEBUG"] = "false"
        reloaded = importlib.reload(main_mod)
        assert reloaded.app.docs_url is None
        assert reloaded.app.redoc_url is None
        assert reloaded.app.openapi_url is None
        assert reloaded._allow_creds is True
    finally:
        if orig_env is None:
            os.environ.pop("API_ENV", None)
        else:
            os.environ["API_ENV"] = orig_env
        if orig_dbg is None:
            os.environ.pop("AQUAGUARD_DEBUG", None)
        else:
            os.environ["AQUAGUARD_DEBUG"] = orig_dbg
        importlib.reload(main_mod)


def test_model_lru_cache_reuses_and_bounds_instances(tmp_path):
    inference_mod.clear_model_cache()
    created_paths = []

    class DummyYOLO:
        def __init__(self, path):
            created_paths.append(str(path))

    # Temporarily install non-mock class on module so _load_cached_yolo exercises cache
    orig_yolo = inference_mod.YOLO
    inference_mod.YOLO = DummyYOLO
    try:
        models = []
        for idx in range(4):
            p = tmp_path / f"m{idx}.pt"
            p.write_bytes(b"pt")
            models.append(p)

        # Same path loaded twice -> constructor called once
        a1 = inference_mod._load_cached_yolo(models[0])
        a2 = inference_mod._load_cached_yolo(models[0])
        assert a1 is a2
        assert len(created_paths) == 1

        # Fill beyond _MAX_CACHED_MODELS (3) -> oldest evicted cleanly
        for m in models[1:]:
            inference_mod._load_cached_yolo(m)
        stats = inference_mod.get_model_cache_stats()
        assert stats["cached_models"] == stats["max_cached_models"] == 3
    finally:
        inference_mod.YOLO = orig_yolo
        inference_mod.clear_model_cache()


# ---------------------------------------------------------------------------
# 4. Final Audit Regression & Concurrency Tests (Audits 1-4)
# ---------------------------------------------------------------------------


def test_audit1_all_formats_and_mp4_atom_layouts_and_short_chunks(tmp_path):
    # Legitimate image & video signatures (including TIFF, MKV, trailing-moov & skip/wide MP4 atoms)
    assert check_magic_bytes(b"II*\x00\x08\x00\x00\x00", ".tif", "image") is True
    assert check_magic_bytes(b"MM\x00*\x00\x00\x00\x08", ".tiff", "image") is True
    assert check_magic_bytes(b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81", ".mkv", "video") is True
    for atom in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"uuid", b"styp"):
        assert check_magic_bytes(b"\x00\x00\x00\x18" + atom + b"isom", ".mp4", "video") is True

    # Real OpenCV MP4 clip where `moov` appears near the end (non-faststart)
    import cv2
    import numpy as np

    mp4_path = tmp_path / "trailing_moov.mp4"
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()
    raw_mp4 = mp4_path.read_bytes()
    assert raw_mp4.find(b"moov") > raw_mp4.find(b"mdat")

    with mp4_path.open("rb") as fh:
        saved_p, _, size_b = save_and_validate_upload(
            file_obj=fh,
            filename="trailing_moov.mp4",
            content_type="video/mp4",
            dest_dir=tmp_path,
            media_kind="video",
            max_bytes=5 * 1024 * 1024,
        )
    assert saved_p.exists() and size_b == len(raw_mp4)
    saved_p.unlink(missing_ok=True)

    # Short-chunk reader delivering 4 bytes per read should not fail multi-byte header validation
    class TinyChunkStream:
        def __init__(self, data: bytes):
            self._data = data
            self._pos = 0

        def seek(self, pos: int) -> None:
            self._pos = pos

        def read(self, _n: int = -1) -> bytes:
            chunk = self._data[self._pos : self._pos + 4]
            self._pos += len(chunk)
            return chunk

    webp_payload = b"RIFF\x24\x00\x00\x00WEBPVP8 \x18\x00\x00\x00" + (b"\x00" * 32)
    saved_webp, _, webp_sz = save_and_validate_upload(
        file_obj=TinyChunkStream(webp_payload),
        filename="photo.webp",
        content_type="image/webp",
        dest_dir=tmp_path,
        media_kind="image",
        max_bytes=1024 * 1024,
    )
    assert saved_webp.exists() and webp_sz == len(webp_payload)
    saved_webp.unlink(missing_ok=True)


def test_audit1_malformed_media_with_valid_magic_bytes_rejected_and_cleaned(client):
    from app.main import PREDICTIONS_DIR

    before = set(PREDICTIONS_DIR.glob("upload_*"))

    corrupt_jpg = io.BytesIO(b"\xff\xd8\xff\xe0\x00\x10JFIF_CORRUPT_BODY")
    res_img = client.post(
        "/api/v1/predict/image",
        files={"file": ("corrupt.jpg", corrupt_jpg, "image/jpeg")},
    )
    assert res_img.status_code == 400

    corrupt_mp4 = io.BytesIO(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00CORRUPT_STREAM")
    res_vid = client.post(
        "/api/v1/predict/video",
        files={"file": ("corrupt.mp4", corrupt_mp4, "video/mp4")},
    )
    assert res_vid.status_code == 400

    after = set(PREDICTIONS_DIR.glob("upload_*"))
    assert after == before


def test_audit2_concurrent_cold_load_dedup_and_predict_synchronization(tmp_path):
    import threading
    import time
    import numpy as np

    inference_mod.clear_model_cache()
    init_calls = []
    init_lock = threading.Lock()
    concurrent_in_model = 0
    max_concurrent_in_model = 0
    state_lock = threading.Lock()

    class MockResult:
        boxes = ()
        names = {0: "plastic"}

    class ThreadTrackingYOLO:
        def __init__(self, path):
            with init_lock:
                init_calls.append(str(path))
            time.sleep(0.05)

        def predict(self, source, **_kwargs):
            nonlocal concurrent_in_model, max_concurrent_in_model
            with state_lock:
                concurrent_in_model += 1
                max_concurrent_in_model = max(max_concurrent_in_model, concurrent_in_model)
            time.sleep(0.03)
            with state_lock:
                concurrent_in_model -= 1
            return [MockResult()]

    model_a = tmp_path / "model_a.pt"
    model_b = tmp_path / "model_b.pt"
    model_a.write_bytes(b"pt_a")
    model_b.write_bytes(b"pt_b")

    orig_yolo = inference_mod.YOLO
    inference_mod.YOLO = ThreadTrackingYOLO
    try:
        # 1. Cold-load deduplication on identical model path
        detectors = []
        errors = []
        barrier = threading.Barrier(4)

        def load_worker():
            try:
                barrier.wait(timeout=5)
                detectors.append(inference_mod.PlasticDetector(model_path=model_a))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=load_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        assert not errors
        assert len(init_calls) == 1
        assert len({id(d.model) for d in detectors}) == 1

        # 2. Concurrent predict calls sharing one cached YOLO must be serialized per model lock
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        pred_barrier = threading.Barrier(4)
        pred_errors = []

        def predict_worker(det):
            try:
                pred_barrier.wait(timeout=5)
                det.predict(frame)
            except Exception as exc:
                pred_errors.append(exc)

        p_threads = [threading.Thread(target=predict_worker, args=(d,)) for d in detectors]
        for t in p_threads:
            t.start()
        for t in p_threads:
            t.join(timeout=5)

        assert not pred_errors
        assert max_concurrent_in_model == 1

        # 3. Different model checkpoints do NOT block each other's predict lock
        det_b = inference_mod.PlasticDetector(model_path=model_b)
        max_concurrent_in_model = 0
        cross_barrier = threading.Barrier(2)
        p1 = threading.Thread(target=lambda: (cross_barrier.wait(5), detectors[0].predict(frame)))
        p2 = threading.Thread(target=lambda: (cross_barrier.wait(5), det_b.predict(frame)))
        p1.start()
        p2.start()
        p1.join(timeout=5)
        p2.join(timeout=5)
        assert max_concurrent_in_model == 2
    finally:
        inference_mod.YOLO = orig_yolo
        inference_mod.clear_model_cache()


def test_audit3_active_upload_not_deleted_by_stale_cleanup_and_disconnect_cleanup(tmp_path):
    active_file = tmp_path / "upload_active123.mp4"
    stale_file = tmp_path / "upload_stale456.mp4"
    active_file.write_bytes(b"active")
    stale_file.write_bytes(b"stale")

    with active_upload_guard(active_file):
        # Even with max_age_seconds=0, active upload must be preserved while stale file is removed
        removed = cleanup_stale_uploads(tmp_path, max_age_seconds=0)
        assert removed == 1
        assert active_file.exists()
        assert not stale_file.exists()

    # Once guard exits, cleanup can remove it cleanly
    removed_after = cleanup_stale_uploads(tmp_path, max_age_seconds=0)
    assert removed_after == 1
    assert not active_file.exists()

    # Cancellation (BaseException) mid-upload must unlink partial temporary file
    import asyncio

    class CancellingStream:
        def __init__(self):
            self.calls = 0

        def seek(self, _pos: int) -> None:
            pass

        def read(self, _n: int = -1) -> bytes:
            self.calls += 1
            if self.calls == 1:
                return b"\xff\xd8\xff\xe0" + (b"\x00" * 64)
            raise asyncio.CancelledError("client disconnected")

    with pytest.raises(asyncio.CancelledError):
        save_and_validate_upload(
            file_obj=CancellingStream(),
            filename="disconnect.jpg",
            content_type="image/jpeg",
            dest_dir=tmp_path,
            media_kind="image",
            max_bytes=1024 * 1024,
        )
    assert list(tmp_path.glob("upload_*")) == []


def test_audit4_ready_fails_when_checkpoint_corrupt_or_engine_missing(client, tmp_path):
    corrupt_ckpt = tmp_path / "corrupt_best.pt"
    corrupt_ckpt.write_bytes(b"not a valid torch/yolo checkpoint C:\\secret")

    with patch("app.main.resolve_model_path", return_value=corrupt_ckpt):
        res_corrupt = client.get("/api/v1/ready")
    assert res_corrupt.status_code == 503
    assert res_corrupt.json()["ready"] is False
    assert "C:\\" not in res_corrupt.text
    assert "corrupt_best" not in res_corrupt.text

    with patch("app.main.PlasticDetector", None):
        res_no_engine = client.get("/api/v1/ready")
    assert res_no_engine.status_code == 503
    assert res_no_engine.json()["status"] == "not_ready"
