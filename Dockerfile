# ---- Retail Product Image Classifier : API container ----
FROM python:3.11-slim

# System deps kept minimal; pillow needs libjpeg/zlib at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libjpeg62-turbo zlib1g \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (better layer caching).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source, deployment code, and trained model weights.
COPY src/ ./src/
COPY deployment/ ./deployment/
COPY models/ ./models/

ENV MODEL_VERSION=v2 \
    MODEL_PATH=models/model_v2.pt \
    PYTHONUNBUFFERED=1

EXPOSE 8000

# Basic container healthcheck hitting the /health endpoint.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; \
    sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "deployment.app:app", "--host", "0.0.0.0", "--port", "8000"]
