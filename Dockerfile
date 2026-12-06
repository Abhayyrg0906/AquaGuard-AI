# AquaGuard AI — Production Container Image (CPU)
# NOTE: Docker CLI is not installed on the local Windows build host; image build
# and container startup should be validated in a Docker-enabled target environment.

FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    API_ENV=production \
    AQUAGUARD_DEBUG=false \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    DEVICE=cpu \
    AQUAGUARD_MODEL=baseline \
    YOLO_CONFIG_DIR=/app/.ultralytics

# System libraries required by OpenCV and H.264 MP4 fallback encoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-prod.txt ./
RUN pip install --upgrade pip && pip install -r requirements-prod.txt

COPY app/ ./app/
COPY ml_pipeline/ ./ml_pipeline/
COPY .env.example ./.env.example
# Required runtime model weights & sample assets (mount or copy checkpoints as needed)
COPY artifacts/training/baseline-10ep/weights/best.pt ./artifacts/training/baseline-10ep/weights/best.pt
COPY artifacts/sample_data/ ./artifacts/sample_data/
COPY artifacts/evaluation/ ./artifacts/evaluation/

RUN mkdir -p /app/.ultralytics /app/artifacts/predictions/web/segmentation \
    && useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/ready', timeout=3)"

# Single worker preserves process-local VideoSessionStore consistency
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-graceful-shutdown", "30"]
