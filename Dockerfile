# ==============================================================================
# Production Dockerfile for California Housing MLOps FastAPI Service
# ==============================================================================
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOUSING_MODEL_DIR=/app/models \
    HOUSING_CONFIG_PATH=/app/params.yaml

WORKDIR /app

# Create non-root user for security best practices
RUN adduser --disabled-password --gecos "" appuser

# Install dependencies first for optimal Docker layer caching
COPY requirements.txt ./
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

COPY pyproject.toml params.yaml ./
COPY src/ ./src/
RUN pip install --no-deps .

# Copy trained model artifacts if present (or mount volume via docker-compose)
COPY models/ ./models/

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "housing_mlops.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
