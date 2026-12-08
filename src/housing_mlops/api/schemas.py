"""Strict Pydantic v2 request/response schemas for the FastAPI prediction service."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class HousingFeatures(BaseModel):
    """Input features for a single California residential district."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "MedInc": 8.3252,
                "HouseAge": 41.0,
                "AveRooms": 6.9841,
                "AveBedrms": 1.0238,
                "Population": 322.0,
                "AveOccup": 2.5556,
                "Latitude": 37.88,
                "Longitude": -122.23,
            }
        }
    )

    MedInc: float = Field(
        ..., gt=0.0, le=50.0, description="Revenu médian (en dizaines de milliers de $)"
    )
    HouseAge: float = Field(
        ..., ge=0.0, le=150.0, description="Âge médian des habitations (années)"
    )
    AveRooms: float = Field(
        ..., gt=0.1, le=300.0, description="Nombre moyen de pièces par logement"
    )
    AveBedrms: float = Field(
        ..., gt=0.1, le=100.0, description="Nombre moyen de chambres par logement"
    )
    Population: float = Field(..., ge=1.0, le=100000.0, description="Population totale du district")
    AveOccup: float = Field(
        ..., gt=0.1, le=2000.0, description="Nombre moyen d'occupants par logement"
    )
    Latitude: float = Field(..., ge=32.0, le=42.5, description="Latitude GPS (Californie)")
    Longitude: float = Field(..., ge=-125.0, le=-113.5, description="Longitude GPS (Californie)")


class PredictionResponse(BaseModel):
    """Prediction result in raw dataset units ($100k) and USD."""

    predicted_med_house_val: float = Field(
        ..., description="Valeur médiane prédite (en centaines de milliers de $)"
    )
    predicted_price_usd: float = Field(..., description="Prix médian prédit en dollars US ($)")
    model_version: str = Field(..., description="Identifiant du run MLflow / version du modèle")


class BatchPredictionRequest(BaseModel):
    """Batch prediction payload (up to 1000 districts per call)."""

    instances: list[HousingFeatures] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""

    count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Service liveness and readiness status."""

    status: str
    model_loaded: bool
    model_name: str | None = None
    mlflow_run_id: str | None = None


class ModelInfoResponse(BaseModel):
    """Model metadata and test performance summary."""

    metadata: dict[str, Any]
