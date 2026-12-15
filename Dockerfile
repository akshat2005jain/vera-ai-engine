# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PORT=8080

WORKDIR /app

# Install runtime dependencies first for optimal layer caching
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application source and helper scripts
COPY src ./src
COPY scripts ./scripts

# Non-root runtime user
RUN useradd --create-home --shell /bin/bash vera \
    && chown -R vera:vera /app
USER vera

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; port=os.environ.get('PORT','8080'); urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/healthz', timeout=3)" || exit 1

# Single async worker preserves consistent in-memory StateStore across /v1/context, /v1/tick, /v1/reply, and /v1/healthz
CMD ["sh", "-c", "exec uvicorn vera.app:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --timeout-keep-alive 30"]
