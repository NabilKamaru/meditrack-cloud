FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    MEDITRACK_DATA_DIR=/tmp/meditrack_data \
    MEDITRACK_WEB_DIST_DIR=/app/web_dist \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    PORT=7860

RUN useradd -m -u 1000 user

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements-cloud.txt ./requirements-cloud.txt
RUN pip install --no-cache-dir -r requirements-cloud.txt

COPY backend/app ./app
COPY backend/weights/yolo11n.onnx ./weights/yolo11n.onnx
COPY backend/weights/yolo11n-pose.onnx ./weights/yolo11n-pose.onnx
COPY backend/weights/meditrack_pills.onnx ./weights/meditrack_pills.onnx
COPY backend/static/meds ./static/meds
COPY mobile/dist ./web_dist

RUN mkdir -p /tmp/meditrack_data/static/frames /tmp/meditrack_data/static/videos /tmp/meditrack_data/static/meds \
    && chmod -R 777 /tmp/meditrack_data \
    && chown -R user:user /app

USER user

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
