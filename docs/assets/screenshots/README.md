# AquaGuard AI — Dashboard Screenshots Directory

This folder is reserved for genuine screenshots of the running AquaGuard AI web dashboard (`http://127.0.0.1:8000/`).

Browser automation (`chrome_devtools` MCP) was unavailable during automated generation, so no mock or synthetic screenshots were generated. Capture the following six views manually at `1440×900` (with no secrets or personal local paths visible):

| Filename | View to Capture |
|---|---|
| `dashboard-overview.png` | Initial dashboard load with `Model Online (CPU)` status and default controls |
| `image-detection.png` | Image Detection tab showing bounding boxes, confidence score, size category, and detections table |
| `video-analysis.png` | Video Analysis tab showing H.264 playable output video and FPS/latency telemetry |
| `model-analytics.png` | Module 4 Model Analytics tab showing grouped comparison bars, threshold calibration line chart, and ONNX benchmark |
| `dark-theme.png` | Default Dark theme (`#111820`) view |
| `light-theme.png` | Light theme (`#F2F5F3`) view toggled from header |

Once added, embed them in `README.md` under **Dashboard Preview** using relative paths (`docs/assets/screenshots/<filename>.png`).
