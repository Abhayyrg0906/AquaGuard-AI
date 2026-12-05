"""AquaGuard AI - ML Pipeline Package."""

from ml_pipeline.config import configure_environment

# Ensure `.env` and project-local `YOLO_CONFIG_DIR` are active before any
# submodule imports `ultralytics`.
configure_environment()
