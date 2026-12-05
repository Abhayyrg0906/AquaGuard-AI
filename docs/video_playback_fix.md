# AquaGuard AI — Video Analysis Playback Fix Report

**Date:** 2026-12-05  
**Issue:** Video inference succeeded (`30` frames processed, telemetry displayed), but the HTML5 `<video>` player remained black with `0:00` duration.

---

## 1. Root Cause Analysis

Inspecting the complete video pipeline (`app/templates/index.html`, `app/static/js/app.js`, `app/main.py`, `ml_pipeline/video_inference.py`) and generated MP4 bytes revealed two root issues:

1. **Incompatible Video Codec (`mp4v` / MPEG-4 Part 2):**
   - `ml_pipeline/video_inference.py` originally encoded outputs using `cv2.VideoWriter_fourcc(*'mp4v')`.
   - Atom inspection of existing outputs (`artifacts/predictions/phase4_baseline_video.mp4` and `artifacts/sample_data/synthetic_test.mp4`) confirmed `fourcc='FMP4'`, `has_mp4v=True`, `has_avc1=False`.
   - Modern HTML5 browsers (Chrome, Edge, Firefox) cannot decode MPEG-4 Part 2 (`mp4v`) inside `<video>` tags, resulting in black frames and `0:00` duration even though HTTP `/media/*.mp4` returned `200 OK`.
   - In addition, `ffmpeg`/`ffprobe` and `libopenh264-1.8.0-win64.dll` were unavailable on the host, while OpenCV's Windows **Media Foundation (`cv2.CAP_MSMF`)** backend successfully writes **Constrained Baseline H.264 / AVC** (`avcC` Profile `66`, `0x40`, Level `22`, `yuv420p`) without needing external dependencies.
   - `cv2.CAP_MSMF` originally wrote `moov` at the end of the file (`ftyp`, `uuid`, `mdat`, `moov`).

2. **Frontend `<video>` Lifecycle & Autoplay Handling:**
   - `<video id="annotated-video-player">` previously had a nested `<source id="video-source" src="">` alongside `autoplay`, and `app.js` assigned `.src` without resetting the prior source or listening for `loadedmetadata`, `loadeddata`, `canplay`, or `error` events.

---

## 2. Implemented Fixes

### 2.1 Browser-Compatible H.264 + `+faststart` Encoding (`ml_pipeline/video_inference.py`)
- Replaced hardcoded `mp4v` with `_open_h264_writer()`, prioritizing:
  1. `cv2.CAP_MSMF` with `avc1` / `H264` (Windows native Constrained Baseline H.264)
  2. `avc1` / `H264` via OpenCV default backend
  3. Temporary `mp4v` → `ffmpeg -c:v libx264 -pix_fmt yuv420p -movflags +faststart` fallback when `ffmpeg` CLI is available
  4. Explicit `RuntimeError` if no H.264 encoder is available (never silently writing an unplayable `mp4v` file)
- Added even-dimension normalization (`width % 2 == 0`, `height % 2 == 0`) required by H.264 `yuv420p`.
- Implemented `relocate_moov_faststart()` in pure Python to relocate the `moov` atom immediately before `mdat` and patch `stco`/`co64` chunk offsets so browsers receive metadata immediately.
- Added `inspect_video_file()` to verify `avc1` atom presence, `faststart` atom ordering, and independent OpenCV frame decodability after writing.
- Exposed `video_codec: "h264"` in `process_video()` return metrics and `ActiveVideoPredictionResponse` in `app/main.py`.

### 2.2 Media Serving Verification (`app/main.py`)
- Confirmed `/media` (`StaticFiles(directory=PREDICTIONS_DIR)`) serves generated `.mp4` files with:
  - `HTTP 200 OK`
  - `Content-Type: video/mp4`
  - `Accept-Ranges: bytes`
  - `HTTP 206 Partial Content` on `Range: bytes=0-1023` seeking requests
- Preserved `finally:` cleanup removing temporary `upload_*` inputs immediately while retaining rendered `/media/annotated_video_*.mp4` outputs for playback.

### 2.3 Frontend Video Playback (`app/templates/index.html`, `app/static/js/app.js`)
- Removed `autoplay` (no uninvited autoplay with sound) and redundant empty `<source>` tag; enabled `controls`, `playsinline`, `preload="auto"`, and `muted`.
- Added `#stat-video-duration` in `#video-run-meta` to display loaded video duration and dimensions (`<duration> (<width>×<height> • H.264 MP4) • ready`).
- Updated `renderVideoResults()` to pause and clear any previous video source (`removeAttribute('src')` + `load()`) before binding the new `/media/annotated_video_*.mp4` URL and attaching `loadedmetadata`, `loadeddata`, `canplay`, and `error` handlers with descriptive decode/network error reporting.

---

## 3. Verification Results

| Check | Scope | Result |
|---|---|---|
| **Baseline H.264 Output & Media Probe** | `POST /api/v1/predict/video` (`baseline`, `conf=0.25`) + live `uvicorn` HTTP probe | `30` frames, `30` detections, `324,457` B, `atoms=["ftyp","uuid","moov","mdat"]`, `has_avc1=true`, `faststart=true`, `decodable=true`, `/media` HTTP `200` (`video/mp4`) & Range `206` |
| **Experiment B H.264 Output & Media Probe** | `POST /api/v1/predict/video` (`experiment_b`, `conf=0.45`) + live `uvicorn` HTTP probe | `30` frames, `30` detections, `324,458` B, `atoms=["ftyp","uuid","moov","mdat"]`, `has_avc1=true`, `faststart=true`, `decodable=true`, `/media` HTTP `200` (`video/mp4`) & Range `206` |
| **Full Automated Test Suite** | `python -m pytest -v` (including `test_browser_compatible_h264_faststart_and_range_streaming`) | **153 passed, 0 failed** (1 `StarletteDeprecationWarning`) in `25.87s` |
| **Frontend JS Syntax Check** | `node --check app/static/js/app.js` & `charts.js` | **Passed** (exit code `0`) |

---

## 4. Honest Browser Verification Limitation

- Live Chrome DevTools (`chrome_devtools` MCP) could not connect on this host due to `Invalid DevToolsActivePort '9222'` / Chrome remote debugging not being active.
- While backend H.264 `avc1` encoding, `moov` `+faststart` atom ordering, independent OpenCV decoding, HTTP `200`/`206` Range streaming, and frontend DOM/event wiring are all verified, **interactive visual playback inside a live Chrome `<video>` element remains pending user confirmation** at `http://127.0.0.1:8000/`.
