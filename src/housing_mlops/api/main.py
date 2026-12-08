"""Production FastAPI inference API with Pydantic validation and Prometheus observability."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from housing_mlops import __version__
from housing_mlops.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    HousingFeatures,
    ModelInfoResponse,
    PredictionResponse,
)
from housing_mlops.predict import HousingPredictor

logger = logging.getLogger(__name__)

# Prometheus metrics for production observability
PREDICTION_REQUESTS = Counter(
    "housing_prediction_requests_total",
    "Total number of prediction requests received",
    ["endpoint", "status"],
)
PREDICTION_LATENCY = Histogram(
    "housing_prediction_latency_seconds",
    "Latency of prediction endpoints in seconds",
    ["endpoint"],
)
PREDICTED_PRICE_DISTRIBUTION = Histogram(
    "housing_predicted_price_100k",
    "Distribution of predicted median house values ($100k) for online drift monitoring",
    buckets=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0],
)


def create_app(model_dir: str | Path | None = None) -> FastAPI:
    """Application factory supporting dependency injection for unit tests."""
    resolved_model_dir = Path(model_dir or os.getenv("HOUSING_MODEL_DIR", "models"))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            app.state.predictor = HousingPredictor(model_dir=resolved_model_dir)
            logger.info("Loaded model bundle from %s", resolved_model_dir.resolve())
        except FileNotFoundError as exc:
            app.state.predictor = None
            logger.warning("Model bundle not loaded at startup: %s", exc)
        yield

    app = FastAPI(
        title="California Housing Price Prediction API (MLOps)",
        description=(
            "API d'inférence MLOps servant le modèle MLP entraîné sur California Housing "
            "avec pipeline de feature engineering sans data leakage, validation Pydantic "
            "et métriques Prometheus."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    def _get_predictor() -> HousingPredictor:
        predictor: HousingPredictor | None = getattr(app.state, "predictor", None)
        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail="Model artifacts are not loaded. Run the training pipeline first.",
            )
        return predictor

    index_html_path = Path(__file__).parent / "static" / "index.html"

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home() -> HTMLResponse:
        if not index_html_path.exists():
            raise HTTPException(status_code=404, detail="Web UI file not found.")
        return HTMLResponse(content=index_html_path.read_text(encoding="utf-8"))

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        predictor: HousingPredictor | None = getattr(app.state, "predictor", None)
        if predictor is None:
            return HealthResponse(status="degraded", model_loaded=False)
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_name=predictor.metadata.get("model_name"),
            mlflow_run_id=predictor.metadata.get("mlflow_run_id"),
        )

    @app.get("/model-info", response_model=ModelInfoResponse, tags=["Model"])
    def model_info() -> ModelInfoResponse:
        predictor = _get_predictor()
        return ModelInfoResponse(metadata=predictor.metadata)

    @app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
    def predict(features: HousingFeatures) -> PredictionResponse:
        start = time.perf_counter()
        try:
            predictor = _get_predictor()
            result = predictor.predict_one(features.model_dump())
            version = str(predictor.metadata.get("mlflow_run_id") or __version__)

            PREDICTED_PRICE_DISTRIBUTION.observe(result["predicted_med_house_val"])
            PREDICTION_REQUESTS.labels(endpoint="/predict", status="200").inc()
            return PredictionResponse(
                predicted_med_house_val=result["predicted_med_house_val"],
                predicted_price_usd=result["predicted_price_usd"],
                model_version=version,
            )
        except HTTPException:
            PREDICTION_REQUESTS.labels(endpoint="/predict", status="503").inc()
            raise
        except Exception as exc:
            PREDICTION_REQUESTS.labels(endpoint="/predict", status="500").inc()
            logger.exception("Prediction failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            PREDICTION_LATENCY.labels(endpoint="/predict").observe(time.perf_counter() - start)

    @app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
    def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
        start = time.perf_counter()
        try:
            predictor = _get_predictor()
            payloads = [item.model_dump() for item in request.instances]
            results = predictor.predict_batch(payloads)
            version = str(predictor.metadata.get("mlflow_run_id") or __version__)

            responses = []
            for res in results:
                PREDICTED_PRICE_DISTRIBUTION.observe(res["predicted_med_house_val"])
                responses.append(
                    PredictionResponse(
                        predicted_med_house_val=res["predicted_med_house_val"],
                        predicted_price_usd=res["predicted_price_usd"],
                        model_version=version,
                    )
                )
            PREDICTION_REQUESTS.labels(endpoint="/predict/batch", status="200").inc()
            return BatchPredictionResponse(count=len(responses), predictions=responses)
        except HTTPException:
            PREDICTION_REQUESTS.labels(endpoint="/predict/batch", status="503").inc()
            raise
        finally:
            PREDICTION_LATENCY.labels(endpoint="/predict/batch").observe(
                time.perf_counter() - start
            )

    @app.get("/metrics", tags=["Observability"])
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
