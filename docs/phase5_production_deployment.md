# AquaGuard AI — Phase 5: Production Deployment & Hardening

**Document Version:** 1.0  
**Scope:** Security hardening, performance & reliability improvements, production configuration, readiness probing, container packaging, and live end-to-end verification of AquaGuard AI.

---

## 1. Executive Summary

Phase 5 hardens the existing AquaGuard AI FastAPI application (`app/main.py`) and inference pipeline (`ml_pipeline/`) for production deployment without modifying or retraining any YOLO checkpoints. `baseline` (`artifacts/training/baseline-10ep/weights/best.pt`) remains the active production default.

### Key Deliverables Implemented
- **Upload & Path Security (`ml_pipeline/security.py`, `app/main.py`):** Strict extension allow-lists, MIME-to-extension checking, chunk-buffered magic-byte inspection (`32`-byte buffer covering leading & trailing-`moov` MP4/ISO BMFF atoms), chunked streaming size limits (`HTTP 413`), filename sanitization, `sample_path` canonical traversal protection (`HTTP 403`), `BaseException` cancellation-safe cleanup, and `active_upload_guard` protection during stale cleanup.
- **Response & API Hardening (`app/main.py`, `ml_pipeline/config.py`):** Environment-driven CORS (`API_CORS_ORIGINS`, never combining wildcard `*` with `allow_credentials=True`), HTTP security headers middleware, suppression of `/docs`, `/redoc`, and `/openapi.json` in `production` mode (`API_ENV=production` & `AQUAGUARD_DEBUG=false`), generic HTTP `500` error messages without internal tracebacks, and workspace-relative `model_path` / sanitized `image_metadata.source` strings with no host OS path leakage.
- **Model Caching & Concurrency Control (`ml_pipeline/inference.py`, `app/main.py`):** Thread-safe bounded LRU YOLO model cache (`_YOLO_MODEL_CACHE`, max `3` weights) with per-key cold-load deduplication (`_KEY_LOAD_LOCKS`) and narrow per-model `threading.RLock()` around `self.model.predict(...)`, plus bounded threading semaphores (`MAX_CONCURRENT_INFERENCE=4`, `MAX_CONCURRENT_VIDEO_JOBS=2`) returning `HTTP 503` when capacity is reached.
- **Readiness Probe & Lifespan Hygiene (`app/main.py`):** `GET /api/v1/ready` readiness check verifying runtime inference engines, writable predictions storage, and actual loadability of the active `baseline` checkpoint via `PlasticDetector` (`200` once ready, `503` without leaking paths on failure), plus FastAPI `lifespan` startup/shutdown temporary upload cleanup with structured logging.
- **Deployment Packaging:** Clean verified `requirements-prod.txt`, expanded `.env.example`, `Dockerfile` (`python:3.14-slim`, non-root `appuser`, `HEALTHCHECK` against `/api/v1/ready`), and `.dockerignore`.
- **Automated & Live Verification:** 25 hardening & audit tests in [`tests/test_phase5_hardening.py`](../tests/test_phase5_hardening.py) plus live `uvicorn` HTTP E2E checks across inference, ByteTrack tracking, Range media streaming, and exports.

---

## 2. Security Controls Implemented

### 2.1 Upload Validation (`ml_pipeline/security.py`)

All file uploads to `/api/v1/predict/image` and `/api/v1/predict/video` stream through `save_and_validate_upload(...)` using `64 KB` chunks:

| Control | Image Rules | Video Rules | Failure Status |
|---|---|---|---|
| **Filename Sanitization** | `sanitize_filename()` strips `/` & `\\` traversal segments, unsafe chars, and caps at 120 chars | Same | Always enforced |
| **Extension Allow-List** | `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tif`, `.tiff` | `.mp4`, `.avi`, `.mov`, `.mkv` | `HTTP 400` |
| **MIME Verification** | Declared `Content-Type` must match extension map (allows `application/octet-stream` for generic CLI uploads) | Same | `HTTP 400` |
| **Magic-Byte Signature** | Verifies JPEG (`FF D8 FF`), PNG, BMP (`BM`), WebP (`RIFF...WEBP`), TIFF (`II*\x00` / `MM\x00*`) across up to `32` buffered initial bytes | Verifies MP4/MOV ISO BMFF (`ftyp`/`moov`/`mdat`/`wide`/`free`/`skip`/`uuid`/`styp`), AVI (`RIFF...AVI `), MKV EBML (`1A 45 DF A3`) across up to `32` buffered bytes | `HTTP 400` |
| **Upload Size Limit** | `MAX_IMAGE_UPLOAD_MB` (default `15` MB) | `MAX_VIDEO_UPLOAD_MB` (default `100` MB) | `HTTP 413` |
| **Temp File Hygiene** | Written under random server name `upload_<hex>.<ext>`, guarded by `active_upload_guard` during inference, and unlinked on completion, rejection, exception, or `BaseException` cancellation | Same | Guaranteed cleanup |

### 2.2 Path Traversal & Information-Leak Prevention
- `resolve_safe_sample_path(sample_path, PROJECT_ROOT, ALLOWED_SAMPLE_ROOTS)` canonicalizes (`resolve()`) the path and verifies containment (`is_relative_to`) within `artifacts/sample_data`, `artifacts/dataset`, `artifacts/yolo_dataset`, `artifacts/yolo_dataset_video_grouped`, and `artifacts/predictions/web` — blocking `../` escapes (`HTTP 403`).
- `to_public_relative_path()` formats checkpoint paths relative to `PROJECT_ROOT` (falling back to filename if outside root) in `/api/v1/health`, `/api/v1/model-info`, `/api/v1/predict/image`, and `/api/v1/predict/video`.
- `/api/v1/predict/image` sanitizes `image_metadata["source"]` to `source_name` instead of leaking temporary server paths.
- Unexpected exceptions return a sanitized `HTTP 500` detail (`"Internal server error during image inference."` / `"Internal server error during video inference."`) while logging details server-side.

### 2.3 HTTP Security Headers & CORS
`security_headers_middleware` attaches headers to every response:
- `X-Content-Type-Options: nosniff`
- `X-Frame-Options: SAMEORIGIN`
- `Referrer-Policy: strict-origin-when-cross-origin`
- `Cache-Control: no-store` on all `/api/*` endpoints

CORS is configured via `API_CORS_ORIGINS` (defaults to `["http://127.0.0.1:8000", "http://localhost:8000"]`). `allow_credentials` is automatically disabled if `"*"` appears in origins.

---

## 3. Performance, Caching & Single-Worker Architecture

### 3.1 Bounded LRU YOLO Model Cache & Narrow Synchronization (`ml_pipeline/inference.py`)
`_get_model_entry(resolved_path)` (with compatibility helper `_load_cached_yolo`) caches up to `_MAX_CACHED_MODELS = 3` `(yolo_instance, threading.RLock())` pairs inside a thread-safe `OrderedDict` guarded by `_YOLO_CACHE_LOCK`, using per-checkpoint `_KEY_LOAD_LOCKS` so concurrent cold starts for the same weights load once without blocking unrelated checkpoints. Inside `PlasticDetector.predict()`, only `self.model.predict(...)` acquires `self._predict_lock`, preventing Ultralytics shared-predictor initialization races on a single cached model while leaving preprocessing, drawing, segmentation, tracking, and different model weights unblocked. Helper diagnostics `get_model_cache_stats()` and `clear_model_cache()` are provided.

### 3.2 Concurrency Guards (`app/main.py`)
Inference routes acquire bounded threading semaphores with `timeout=1.0`:
- Image inference: `_IMAGE_SEMAPHORE` (`MAX_CONCURRENT_INFERENCE`, default `4`) -> `HTTP 503` if busy.
- Video inference + ByteTrack: `_VIDEO_SEMAPHORE` (`MAX_CONCURRENT_VIDEO_JOBS`, default `2`) -> `HTTP 503` if busy.

### 3.3 Single-Worker Constraint (`VideoSessionStore`)
`ml_pipeline.analytics_export.SESSION_STORE` stores completed ByteTrack video session telemetry in process-local memory (LRU bounded to `32` sessions). Because `/api/v1/video/sessions/{session_id}/export/*` and `/report` query this in-memory store, production `uvicorn` deployments **must run with `--workers 1`** unless `SESSION_STORE` is replaced by a shared external store (such as Redis) in a future release.

---

## 4. Environment Configuration (`.env.example`)

| Variable | Default | Description |
|---|---|---|
| `API_ENV` | `development` | Set to `production` to disable Swagger UI (`/docs`, `/redoc`, `/openapi.json`) |
| `AQUAGUARD_DEBUG` | `false` | Overrides docs suppression only when explicitly `true` |
| `API_HOST` | `0.0.0.0` | Bind interface |
| `API_PORT` | `8000` | HTTP port |
| `API_CORS_ORIGINS` | `["http://127.0.0.1:8000","http://localhost:8000"]` | JSON list or comma-separated allowed browser origins |
| `MAX_IMAGE_UPLOAD_MB` | `15` | Max image upload payload size in MiB |
| `MAX_VIDEO_UPLOAD_MB` | `100` | Max video upload payload size in MiB |
| `MAX_CONCURRENT_INFERENCE` | `4` | Max simultaneous image inference requests |
| `MAX_CONCURRENT_VIDEO_JOBS` | `2` | Max simultaneous video inference + tracking jobs |
| `UPLOAD_RETENTION_SECONDS` | `3600` | Age threshold for `cleanup_stale_uploads()` at startup/shutdown |
| `AQUAGUARD_MODEL` | `baseline` | Default checkpoint key (`baseline`, `experiment_b`, `grouped_yolov8n`) |
| `DEVICE` | `cpu` | Inference device (`cpu`, `cuda`, `mps`) |
| `YOLO_CONFIG_DIR` | `./.ultralytics` | Writable Ultralytics settings directory |

---

## 5. Production Deployment Procedures

### 5.1 Direct Virtualenv / Bare-Metal Launch

```powershell
# Activate virtualenv and install slim verified production dependencies
pip install -r requirements-prod.txt

# Production launch (single worker for VideoSessionStore consistency)
$env:API_ENV="production"
$env:AQUAGUARD_DEBUG="false"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --timeout-graceful-shutdown 30
```

Verify readiness before routing traffic:

```powershell
curl.exe -s http://127.0.0.1:8000/api/v1/ready
```

### 5.2 Docker Container Deployment (Unbuilt on Local Host)

A production [`Dockerfile`](../Dockerfile) (`python:3.14-slim`, `libgl1`, `libglib2.0-0`, `ffmpeg`, non-root `appuser`, `HEALTHCHECK` against `/api/v1/ready` with `--start-period=45s`) and [`.dockerignore`](../.dockerignore) are included.

> **Verification Notice:** The `docker` CLI is **not installed** on the local Windows build host, so `docker build` and container execution have **not** been executed in this environment and should be verified in the target Docker host:
>
> ```bash
> docker build -t aquaguard-ai:phase5 .
> docker run --rm -p 8000:8000 \
>   -e API_ENV=production \
>   -e AQUAGUARD_DEBUG=false \
>   -e API_CORS_ORIGINS='["https://aquaguard.example.com"]' \
>   aquaguard-ai:phase5
> ```

### 5.3 Reverse Proxy Recommendation (TLS & Request Sizing)
Place Nginx or Caddy in front of `uvicorn` (`127.0.0.1:8000`) in production for TLS termination and proxy-level upload capping matching `MAX_VIDEO_UPLOAD_MB`:

```nginx
server {
    listen 443 ssl;
    server_name aquaguard.example.com;

    client_max_body_size 110M;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 300s;
    }
}
```

---

## 6. Verification & Current Scope Limits

### 6.1 Live `uvicorn` End-to-End Verification Results
Executed against a live single-worker `uvicorn` server on `http://127.0.0.1:8766`:
- `GET /api/v1/ready` -> `HTTP 200` (`ready: true`, `active_model_key: "baseline"`, `nosniff`, `SAMEORIGIN`, `no-store`)
- `GET /api/v1/health` & `GET /api/v1/model-info` -> `HTTP 200`, `baseline` default active, zero host OS paths leaked
- `GET /` -> `HTTP 200` (HTML dashboard served)
- `POST /api/v1/predict/image` (TrashCan JPG) -> `HTTP 200`, relative `model_path`, sanitized `image_metadata.source`, `/media/` annotated JPG reachable
- `POST /api/v1/predict/video` (8-frame MP4, `enable_tracking=true`) -> `HTTP 200`, `frames_processed=8`, `codec="h264"`, ByteTrack session created
- `GET /media/annotated_video_*.mp4` (`Range: bytes=0-1023`) -> `HTTP 206 Partial Content` (`Content-Range: bytes 0-1023/20213`)
- `GET /api/v1/video/sessions/{id}/export/csv`, `/export/json`, `/report` -> all `HTTP 200`
- Security rejection checks -> spoofed `.jpg` magic bytes (`HTTP 400`), `sample_path=../../.env` traversal (`HTTP 403`), and >15 MiB image upload (`HTTP 413`)

### 6.2 Unverified Items & Known Operational Limits
1. **Clean-Venv PyPI Installation:** All 14 pinned package versions in `requirements-prod.txt` match the verified Python `3.14.7` environment with `pip check` reporting `No broken requirements found`, and `python -m venv` creation succeeded; however, a fresh `pip install -r requirements-prod.txt` from PyPI was not executed inside a blank venv because the execution sandbox disables network access and has an empty local pip cache.
2. **Docker Build & Runtime:** `Dockerfile` and `.dockerignore` were authored cleanly against verified `requirements-prod.txt` packages, but `docker` CLI was absent on the host OS and therefore container build/runtime checks were not run.
3. **Interactive Browser Visual Check:** Phase 5 live verification covered real HTTP endpoints, media range streaming, HTML/JS syntax (`node --check`), and DOM selector checks; an interactive Chromium click-through was not re-executed during Phase 5.
4. **In-Memory Session Store:** `SESSION_STORE` limits horizontal multi-worker scaling unless replaced by Redis/database persistence (`--workers 1` required).
5. **No Built-in Auth/Rate Limiter:** Public internet deployments should enforce authentication and IP rate limiting at the reverse proxy / API gateway layer.
