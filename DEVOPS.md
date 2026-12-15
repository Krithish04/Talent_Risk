# DevOps & MLOps Guide — Talent Risk Scoring System

This document summarizes the DevOps, CI/CD, containerization, observability, security, and Kubernetes setup for the **Talent Risk Scoring System**.

---

## 1. Repository DevOps Structure

| Component | File(s) | Purpose |
| :--- | :--- | :--- |
| **CI Pipeline** | `.github/workflows/ci.yml` | Runs `ruff` lint, `pytest --cov=src`, and Docker build + `/health` & `/ready` smoke test on every push/PR. |
| **Security Scan** | `.github/workflows/security.yml` | Runs `pip-audit` on `requirements.txt` and Trivy container vulnerability scanning (`CRITICAL,HIGH`). |
| **CD Pipeline** | `.github/workflows/cd.yml` | Builds and pushes multi-tag Docker images to GitHub Container Registry (`ghcr.io`) on `main`/`master` or `v*` tags. |
| **MLOps Drift Check** | `.github/workflows/mlops-drift.yml` | Weekly scheduled (`cron`) + manual (`workflow_dispatch`) run of `python -m src.monitoring.drift`. |
| **Container Image** | `docker/Dockerfile`, `.dockerignore` | Multi-stage `python:3.11-slim` build, OS security upgrades, non-root `appuser` (UID `10001`), and `HEALTHCHECK`. |
| **Local Stack** | `docker/docker-compose.yml`, `docker/prometheus.yml` | Runs `talent-scoring-api` (`:8000`), `mlflow` (`:5000`), `prometheus` (`:9090`), and `grafana` (`:3000`). |
| **Kubernetes** | `k8s/deployment.yaml`, `k8s/service.yaml`, `k8s/hpa.yaml` | Non-root `Deployment` with liveness/readiness probes, `ClusterIP` `Service`, and CPU-based `HorizontalPodAutoscaler` (2–6 replicas). |
| **Quality Gates** | `pyproject.toml`, `.pre-commit-config.yaml`, `Makefile` | Configures `ruff`, pre-commit hooks, and one-command developer shortcuts. |

---

## 2. Quick Start (Local)

### Prerequisites
- Python 3.11+
- Docker Desktop (for containerized stack & Trivy scans)

### Run Tests & Linter
```powershell
python -m pytest -v
python -m ruff check src tests pipelines
```

### Run FastAPI Server Locally
```powershell
python -m uvicorn src.serving.main:app --host 0.0.0.0 --port 8000
```

Available endpoints:
- **Dashboard UI:** `http://localhost:8000`
- **Swagger API Docs:** `http://localhost:8000/docs`
- **Liveness Probe:** `http://localhost:8000/health`
- **Readiness Probe:** `http://localhost:8000/ready`
- **Prometheus Metrics:** `http://localhost:8000/metrics`

---

## 3. Docker & Observability Stack

Start the full stack (FastAPI + MLflow + Prometheus + Grafana):
```powershell
docker compose -f docker/docker-compose.yml up -d --build
```

Stop the stack:
```powershell
docker compose -f docker/docker-compose.yml down
```

Service URLs:
- **Talent Risk API:** `http://localhost:8000`
- **MLflow Tracking UI:** `http://localhost:5000`
- **Prometheus:** `http://localhost:9090`
- **Grafana:** `http://localhost:3000` (default login: `admin` / `admin`)

### Custom Prometheus Metrics
Exposed at `/metrics` in `src/serving/main.py`:
- `talent_api_http_requests_total` (labels: `method`, `path`, `status_code`)
- `talent_api_http_request_duration_seconds` (labels: `method`, `path`)
- `talent_predictions_total` (labels: `quadrant`, `mode`)

---

## 4. Security Scanning (Local)

Run Python dependency audit:
```powershell
python -m pip install pip-audit
python -m pip_audit -r requirements.txt
```

Build and scan the Docker image with Trivy:
```powershell
docker build -f docker/Dockerfile -t talent-risk-api:scan .
docker run --rm -v /var/run/docker.sock:/var/run/docker.sock aquasec/trivy:latest image --severity CRITICAL,HIGH --ignore-unfixed talent-risk-api:scan
```

---

## 5. Kubernetes Deployment

1. Update `<your-github-username>` in `k8s/deployment.yaml` to match your GHCR image.
2. Apply the manifests:
```powershell
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/hpa.yaml
```
