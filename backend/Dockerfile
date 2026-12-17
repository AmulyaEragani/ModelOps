FROM python:3.12-slim AS builder
WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY requirements.txt .
RUN python -m venv /venv && /venv/bin/pip install -r requirements.txt

FROM python:3.12-slim
WORKDIR /app
ENV PATH="/venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app MODEL_ARTIFACT_DIR=/data/artifacts
RUN apt-get update && apt-get upgrade -y && rm -rf /var/lib/apt/lists/*
RUN groupadd --gid 10001 modelops && useradd --uid 10001 --gid modelops --create-home modelops
COPY --from=builder /venv /venv
COPY --chown=modelops:modelops app ./app
COPY --chown=modelops:modelops scripts ./scripts
COPY --chown=modelops:modelops tests ./tests
COPY --chown=modelops:modelops pyproject.toml ./pyproject.toml
RUN mkdir -p /data/artifacts && chown -R modelops:modelops /app /data
USER modelops
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
