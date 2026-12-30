# Step 6: Minimal, non-root, CPU-only Docker image for Real-Time Purchase Prediction
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_NUM_THREADS=1 \
    MODEL_VERSION=gru-b-3seed-v1

WORKDIR /app

# Create non-root user
RUN groupadd --system appgroup && useradd --system --gid appgroup --create-home appuser

# Install pinned CPU-only serving packages first (better layer caching)
COPY serve/requirements-serve.txt /app/serve/requirements-serve.txt
RUN pip install --no-cache-dir -r /app/serve/requirements-serve.txt

# Copy ONLY code + frozen GRU B model weights + train-only vocab/scaler (NO data, NO secrets)
COPY features/__init__.py /app/features/__init__.py
COPY features/sequence_data.py /app/features/sequence_data.py
COPY train/__init__.py /app/train/__init__.py
COPY train/gru_model.py /app/train/gru_model.py
COPY serve/__init__.py /app/serve/__init__.py
COPY serve/predictor.py /app/serve/predictor.py
COPY serve/app.py /app/serve/app.py
COPY data/sequences/vocab_scaler.json /app/data/sequences/vocab_scaler.json
COPY models/gru/gru_b_seed42.pt /app/models/gru/gru_b_seed42.pt
COPY models/gru/gru_b_seed43.pt /app/models/gru/gru_b_seed43.pt
COPY models/gru/gru_b_seed44.pt /app/models/gru/gru_b_seed44.pt

RUN chown -R appuser:appgroup /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=2)"

CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-keep-alive", "2", "--timeout-graceful-shutdown", "15"]
