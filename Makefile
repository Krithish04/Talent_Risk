.PHONY: help install lint format test run train docker-build docker-up docker-down

PYTHON ?= python

help:
	@echo "Available targets:"
	@echo "  install       Install runtime and dev dependencies"
	@echo "  lint          Run ruff linter"
	@echo "  format        Format code with ruff"
	@echo "  test          Run pytest suite with coverage"
	@echo "  run           Start FastAPI server locally"
	@echo "  train         Run end-to-end Prefect pipeline"
	@echo "  docker-build  Build production Docker image"
	@echo "  docker-up     Start Docker Compose stack"
	@echo "  docker-down   Stop Docker Compose stack"

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install ruff pytest-cov pre-commit

lint:
	$(PYTHON) -m ruff check src tests pipelines

format:
	$(PYTHON) -m ruff format src tests pipelines

test:
	$(PYTHON) -m pytest -v

run:
	$(PYTHON) -m uvicorn src.serving.main:app --reload --host 0.0.0.0 --port 8000

train:
	$(PYTHON) -m pipelines.workflow

docker-build:
	docker build -f docker/Dockerfile -t talent-risk-api:latest .

docker-up:
	docker compose -f docker/docker-compose.yml up -d --build

docker-down:
	docker compose -f docker/docker-compose.yml down
