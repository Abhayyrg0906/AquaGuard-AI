# AquaGuard AI — UI/UX Redesign & Module 4 Analytics Report

**Date:** 2026-12-05  
**Scope:** Complete visual redesign of the research workbench dashboard (`Dark` default + `Light` mode), responsive two-column layouts, zero-dependency theme-aware SVG analytics charts for Module 4, and authoritative artifact integration.

---

## 1. Visual Design System & Color Palette

The previous navy/neon styling was replaced with a restrained, high-contrast academic research palette designed in CSS variables (`app/static/css/style.css`):

| Design Token | Dark Theme (Default) | Light Theme | Usage |
|---|---|---|---|
| `--bg-main` | `#111820` | `#F2F5F3` | Application canvas background |
| `--bg-header` | `#18232D` | `#FFFFFF` | Header & navigation bar surface |
| `--bg-card` | `#202D38` | `#FFFFFF` | Primary panels & KPI cards |
| `--bg-elevated` | `#263541` | `#F8FAF9` | Nested summary cards, dropzones, table headers |
| `--text-primary` | `#F1F5F7` | `#1D2A2E` | Headings, values, active UI labels |
| `--text-secondary` | `#A8B6C2` | `#4D5E62` | Body descriptions, axis labels |
| `--text-muted` | `#7F909E` | `#647477` | Hints, secondary captions, ticks |
| `--accent-primary` | `#43BFA5` | `#168C79` | Primary CTAs, active tabs, Exp B / PyTorch series |
| `--accent-secondary` | `#75A9C8` | `#397E9A` | Model badge, Baseline / ONNX series |
| `--success` | `#48B985` | `#21865C` | Healthy status & detection confirmation banners |
| `--warning` | `#E7AD58` | `#B87925` | Zero-detection guidance & calibration notices |
| `--error` | `#E47777` | `#C65353` | Invalid input & validation errors |
| `--border` | `#34434F` | `#DCE5E1` | Hairline `1px` panel and table dividers |

Typography uses `Plus Jakarta Sans` (with system UI sans fallback) paired with `JetBrains Mono` (`font-variant-numeric: tabular-nums`) for confidence scores, coordinates, latencies, and KPI numbers.

---

## 2. Theme Switching & Flash Prevention

- **Zero-Flash Boot Script (`app/templates/index.html`):** An inline `<script>` inside `<head>` executes synchronously before `<link rel="stylesheet">` loads, reading `localStorage.getItem('aquaguard_theme')` (defaulting to `'dark'`) and setting `data-theme` on `<html>` (`document.documentElement`).
- **Interactive Toggle (`app/static/js/app.js`):** Clicking `#theme-toggle-btn` toggles between `dark` and `light`, updates `aria-pressed` and sun/moon icon states, persists the choice in `localStorage`, and re-invokes `renderAllAnalyticsCharts()` so all SVG gridlines, axis ticks, legends, and series colors immediately match the active theme.

---

## 3. Dashboard Layout & Module Improvements

- **Header & Navigation:** Replaced emoji-heavy header accents with minimal SVG icons, compact online status indicator (`#system-status-dot`), active checkpoint pill (`#header-model-badge`), Dark/Light switcher (`#theme-toggle-btn`), and clean underline tabs (`Image Detection`, `ROI Segmentation & Features`, `Video Analysis`, `Prediction History`, `Model Analytics`).
- **Image Detection & Video Analysis:** Balanced two-column grids separating controls (`320–410px` column) from outputs; compact dropzones with inline validation banners, local input thumbnail preview, prominent annotated image/video playback, structured detection tables, and clear zero-detection feedback.
- **Prediction History:** Preserves up to 50 recent inference runs in `localStorage` (`aquaguard_prediction_history_v1`) with empty-state card and `Clear History` action without storing extra uploaded files on disk.

---

## 4. Module 4 Analytics & Authoritative Data Sources

Module 4 (`#metrics-tab`) now integrates directly with `GET /api/v1/analytics-summary` in `app/main.py` (with verified fallback JSON matching the same artifacts):

1. **Top-Level KPI Cards:** Displays active checkpoint Precision, Recall, mAP@0.5, and mAP@0.5:0.95 alongside exact Phase 3 `rect=True` delta pills when inspecting Experiment B (`+2.51 pp`, `+2.14 pp`, `+2.32 pp`, `+0.51 pp`) or `Default` when inspecting Original Baseline.
2. **Model Performance Comparison (Grouped Bar Chart + Summary Table):**
   - Source: [`artifacts/evaluation/phase3_comparison/comparison_summary.json`](file:///c:/Projects/AquaGuard-AI/artifacts/evaluation/phase3_comparison/comparison_summary.json) (`validation_rect_true`: `imgsz=640`, `rect=True`, `iou=0.7`, `device=cpu`, 341 images / 374 instances).
   - Explicitly labels Experiment B as **Partially Trained (`17/30` epochs)**.
3. **Confidence Threshold Calibration Line Chart:**
   - Source: [`artifacts/evaluation/phase4_benchmark.json`](file:///c:/Projects/AquaGuard-AI/artifacts/evaluation/phase4_benchmark.json) across thresholds `0.25`, `0.35`, `0.40`, `0.45`, `0.49` (`nms_iou=0.45`, `match_iou=0.50`).
   - Interactive mode switcher (`P & R` vs `F1 Score`) with exact TP/FP/FN tooltips and prominent disclaimer noting validation-set calibration only (`38/41` val video ID overlap).
4. **PyTorch vs ONNX Runtime Benchmark Chart:**
   - Source: [`artifacts/evaluation/onnx_benchmark.json`](file:///c:/Projects/AquaGuard-AI/artifacts/evaluation/onnx_benchmark.json).
   - Strictly separated by measurement condition via segmented buttons (`25 Images (640×640)` vs `30-Frame Video (480×270)`).
5. **Expandable Configuration & Provenance Panels:** `<details>` accordions documenting default vs optional checkpoint status, `artifacts/yolo_dataset/` training provenance, and ready `artifacts/yolo_dataset_video_grouped/` (`1,402` train / `351` val, `0` shared video IDs).

---

## 5. Frontend Dependencies

- **Zero external JS chart libraries added.** Created self-contained SVG charting module [`app/static/js/charts.js`](file:///c:/Projects/AquaGuard-AI/app/static/js/charts.js) (~370 lines) so Module 4 charts work reliably offline without third-party CDN risk.

---

## 6. Verification Results & Limitations

- **Full Pytest Suite (`python -m pytest -v`):** **152 passed, 0 failed** (1 `StarletteDeprecationWarning`) in `21.18s`, including `test_analytics_summary_endpoint_and_ui_theme_assets` verifying `/api/v1/analytics-summary`, theme assets, and 100% DOM ID alignment between JS (`app.js` + `charts.js`) and `index.html`.
- **JavaScript Syntax Check:** `node --check app/static/js/app.js` and `node --check app/static/js/charts.js` both passed (exit code `0`).
- **Visual Browser Automation Limitation:** Automated real-browser Chrome DevTools execution remains pending in this host session because `chrome_devtools` MCP failed to connect (`DevToolsActivePort` not enabled) and `playwright`/`selenium` are not installed. Visual verification in Chrome/Edge (`http://127.0.0.1:8000/`) should be confirmed interactively prior to live demonstration.
