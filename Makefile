.PHONY: install prepare train evaluate drift pipeline serve mlflow-ui test lint docker-build docker-up

install:
	pip install -e ".[dev]"

prepare:
	python -m housing_mlops.data --config params.yaml

train:
	python -m housing_mlops.train --config params.yaml

evaluate:
	python -m housing_mlops.evaluate --config params.yaml

drift:
	python -m housing_mlops.monitoring --config params.yaml

pipeline: prepare train evaluate drift

serve:
	uvicorn housing_mlops.api.main:app --host 0.0.0.0 --port 8000 --reload

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

test:
	pytest

lint:
	ruff check src tests

docker-build:
	docker build -t housing-mlops-api:latest .

docker-up:
	docker compose up --build
