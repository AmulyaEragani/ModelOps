from __future__ import annotations

import csv
import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from io import StringIO
from threading import Lock
from typing import Annotated, Any
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from app.config import HISTORY_LIMIT
from app.model_service import ModelService
from app.schemas import BatchPredictionOutput, PredictionInput, PredictionOutput


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps({"timestamp": datetime.now(UTC).isoformat(), "level": record.levelname,
                           "logger": record.name, "message": record.getMessage()})


handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logging.basicConfig(level=logging.INFO, handlers=[handler])
logger = logging.getLogger("modelops.api")

REQUESTS = Counter("modelops_api_requests_total", "Total API requests", ["method", "path", "status"])
LATENCY = Histogram("modelops_api_request_duration_seconds", "API request latency", ["method", "path"])
PREDICTIONS = Counter("modelops_predictions_total", "Predictions served", ["outcome"])
MODEL_VERSION = Gauge("modelops_model_version_info", "Loaded model version", ["version"])
READY = Gauge("modelops_ready", "Whether the model is ready")

service = ModelService()
history: list[dict[str, Any]] = []
history_lock = Lock()
telemetry: list[dict[str, Any]] = []
telemetry_lock = Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        service.load()
        service.record_version()
        MODEL_VERSION.labels(version=service.metadata["version"]).set(1)
        READY.set(1)
    except Exception:
        logger.exception("model_load_failed")
        READY.set(0)
    yield


app = FastAPI(title="ModelOps API", version="1.0.0", lifespan=lifespan, description="Predictive maintenance model serving API")


@app.middleware("http")
async def instrument(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    path = request.url.path
    elapsed = time.perf_counter() - started
    LATENCY.labels(request.method, path).observe(elapsed)
    REQUESTS.labels(request.method, path, str(response.status_code)).inc()
    if path != "/api/v1/telemetry":
        with telemetry_lock:
            telemetry.append({"timestamp": datetime.now(UTC).isoformat(), "latency_ms": round(elapsed * 1000, 3),
                              "status": response.status_code, "path": path})
            del telemetry[:-200]
    response.headers["X-Request-ID"] = str(uuid4())
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        content={"detail": "Input validation failed", "errors": exc.errors()})


@app.exception_handler(Exception)
async def unhandled_error(_: Request, exc: Exception):
    logger.exception("unhandled_api_error", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def ensure_ready() -> None:
    if service.model is None:
        raise HTTPException(status_code=503, detail="Model is not ready")


def append_history(item: PredictionInput, result: PredictionOutput) -> None:
    entry = {"timestamp": datetime.now(UTC).isoformat(), "input": item.model_dump(), **result.model_dump()}
    with history_lock:
        history.insert(0, entry)
        del history[HISTORY_LIMIT:]


@app.get("/healthz", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz", tags=["system"])
def ready() -> dict[str, str]:
    ensure_ready()
    return {"status": "ready", "model_version": service.metadata["version"]}


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/api/v1/predictions", response_model=PredictionOutput, status_code=status.HTTP_200_OK, tags=["predictions"])
def predict(item: PredictionInput) -> PredictionOutput:
    ensure_ready()
    try:
        result = service.predict(item)
        append_history(item, result)
        PREDICTIONS.labels(outcome=result.label).inc()
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("prediction_failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc


@app.post("/api/v1/predictions/batch", response_model=BatchPredictionOutput, tags=["predictions"])
async def batch_predict(file: Annotated[UploadFile, File(...)]) -> BatchPredictionOutput:
    ensure_ready()
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Upload a CSV file")
    payload = (await file.read()).decode("utf-8-sig", errors="strict")
    rows = list(csv.DictReader(StringIO(payload)))
    if not rows:
        raise HTTPException(status_code=422, detail="CSV contains no data rows")
    if len(rows) > 1000:
        raise HTTPException(status_code=413, detail="Batch limit is 1000 rows")
    predictions: list[PredictionOutput] = []
    for index, row in enumerate(rows, start=2):
        try:
            item = PredictionInput.model_validate(row)
            result = service.predict(item)
            append_history(item, result)
            PREDICTIONS.labels(outcome=result.label).inc()
            predictions.append(result)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid CSV row {index}: {exc}") from exc
    return BatchPredictionOutput(predictions=predictions, total=len(predictions))


@app.get("/api/v1/model", tags=["model"])
def model_info() -> dict[str, Any]:
    ensure_ready()
    return service.info()


@app.get("/api/v1/model/versions", tags=["model"])
def model_versions() -> list[dict[str, Any]]:
    ensure_ready()
    return service.versions()


@app.get("/api/v1/model/evaluation", tags=["model"])
def model_evaluation() -> dict[str, Any]:
    ensure_ready()
    return service.evaluation()


@app.get("/api/v1/predictions/history", tags=["predictions"])
def prediction_history(limit: int = 50) -> list[dict[str, Any]]:
    if not 1 <= limit <= HISTORY_LIMIT:
        raise HTTPException(status_code=422, detail=f"limit must be 1-{HISTORY_LIMIT}")
    with history_lock:
        return history[:limit]


@app.get("/api/v1/telemetry", tags=["system"])
def request_telemetry(limit: int = 40) -> list[dict[str, Any]]:
    """Recent observed request timings for the local dashboard, not fabricated APM data."""
    if not 1 <= limit <= 200:
        raise HTTPException(status_code=422, detail="limit must be 1-200")
    with telemetry_lock:
        return telemetry[-limit:]
