FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# libgomp1 is required by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# CPU-only PyTorch keeps the image small; the rest comes from requirements.txt
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

COPY configs ./configs
COPY src ./src
COPY evaluation ./evaluation
COPY ui ./ui

RUN useradd -m app && mkdir -p artifacts reports data/raw data/processed && chown -R app /app
USER app

EXPOSE 8000 8501
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s \
    CMD curl -fsS http://localhost:8000/ready || exit 1

# Bandit state supports shared Redis hashes (BANDIT_BACKEND=redis) for multi-worker deployments;
# default 1 worker keeps local memory-backed runs consistent too.
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
