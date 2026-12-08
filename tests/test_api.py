"""Integration tests for FastAPI inference endpoints, validation, and Prometheus metrics."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from housing_mlops.api.main import create_app

VALID_PAYLOAD = {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "Population": 322.0,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23,
}


def test_root_serves_web_ui(trained_model_dir: Path) -> None:
    app = create_app(model_dir=trained_model_dir)
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert "California Housing" in resp.text


def test_health_and_model_info(trained_model_dir: Path) -> None:
    app = create_app(model_dir=trained_model_dir)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["mlflow_run_id"] == "test-run-123"

        info = client.get("/model-info")
        assert info.status_code == 200
        assert info.json()["metadata"]["model_name"] == "TestMLP"


def test_predict_single_and_batch(trained_model_dir: Path) -> None:
    app = create_app(model_dir=trained_model_dir)
    with TestClient(app) as client:
        resp = client.post("/predict", json=VALID_PAYLOAD)
        assert resp.status_code == 200
        data = resp.json()
        assert data["predicted_med_house_val"] >= 0.0
        assert abs(data["predicted_price_usd"] - data["predicted_med_house_val"] * 100_000.0) < 10.0
        assert data["model_version"] == "test-run-123"

        batch_resp = client.post(
            "/predict/batch",
            json={"instances": [VALID_PAYLOAD, VALID_PAYLOAD]},
        )
        assert batch_resp.status_code == 200
        batch_data = batch_resp.json()
        assert batch_data["count"] == 2
        assert len(batch_data["predictions"]) == 2


def test_predict_rejects_invalid_payload_with_422(trained_model_dir: Path) -> None:
    app = create_app(model_dir=trained_model_dir)
    with TestClient(app) as client:
        bad_payload = dict(VALID_PAYLOAD)
        bad_payload["Latitude"] = 10.0  # Outside California bounds -> Pydantic 422
        resp = client.post("/predict", json=bad_payload)
        assert resp.status_code == 422


def test_prometheus_metrics_endpoint(trained_model_dir: Path) -> None:
    app = create_app(model_dir=trained_model_dir)
    with TestClient(app) as client:
        client.post("/predict", json=VALID_PAYLOAD)
        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert "housing_prediction_requests_total" in resp.text
        assert "housing_prediction_latency_seconds" in resp.text
