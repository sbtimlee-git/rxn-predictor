FROM python:3.12-slim

WORKDIR /app

# System libraries required by RDKit rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 \
    libxext6 \
    libexpat1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY artifacts/combined_starter_drfp_xgb.pkl ./artifacts/combined_starter_drfp_xgb.pkl
COPY artifacts/baseline_metrics.json ./artifacts/baseline_metrics.json
COPY data/processed/combined_starter.parquet ./data/processed/combined_starter.parquet

RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir transformers sentencepiece safetensors fastapi uvicorn python-multipart openpyxl && \
    pip install --no-cache-dir --no-build-isolation .

# Writable directories for Hugging Face Spaces non-root container (UID 1000)
RUN mkdir -p /app/data/feedback /tmp/huggingface && chmod -R 777 /app/data /app/artifacts /tmp/huggingface

ENV HF_HOME=/tmp/huggingface
ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn rxn_predictor.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
