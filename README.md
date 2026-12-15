# Talent Risk Scoring System

An enterprise-grade HR workforce analytics platform that predicts **employee attrition risk** and **promotion readiness**, maps employees into an actionable **2x2 Talent Risk & Value Matrix**, and provides **SHAP + LIME explainability**, **fairness auditing**, **Role-Based Access Control (RBAC)**, and **full DevOps/MLOps observability**.

---

## Key Capabilities

### 1. Enterprise Workforce Analytics UI (`src/serving/static/index.html`)
- **Executive Dashboard:** Live KPI cards, interactive **Quadrant Donut** chart, **Department Risk vs. Readiness** SVG bar chart, and probability distribution histograms.
- **Interactive 3D Workforce Risk Landscape:** HTML5 Canvas 3D scatter plot (`X: Promotion Readiness`, `Y: Attrition Risk`, `Z: Tenure`) with mouse-drag rotation, scroll zoom, hover tooltips, and click-to-assess.
- **2x2 Talent Matrix & Employee Directory:** Search, department/quadrant filtering, sorting, pagination, accessible table view, and Admin-only CSV export.
- **Employee Risk Assessment:** Radial SVG gauges, **SHAP + LIME** diverging feature attribution bars, and human-in-the-loop HR review workflow.
- **Governance Modules:** Fairness & Bias Monitoring (80% Disparate Impact rule), Model Monitoring & Approval, Data Management (CSV upload/validation), and Security Audit Logs.

### 2. Machine Learning & Applied Machine Intelligence (`MCA524-5`)
- **Dual Calibrated Models (`v2.0.0`):** `XGBClassifier` with `scale_pos_weight` and `CalibratedClassifierCV` (Platt sigmoid scaling) trained with zero train/test leakage (`src/models/train_attrition.py`, `src/models/train_promotion.py`).
- **Protected Attribute Exclusion:** `gender` and `age` are excluded from predictive features (`src/features/pipeline.py`) and used solely for controlled fairness auditing (`src/explainability/fairness.py`).
- **Autoencoder Anomaly Detection & Deep MLP Benchmark:** `WorkforceAutoencoder` (`20 -> 12 -> 4 -> 12 -> 20`) and regularized `MLPClassifier(64, 32)` (`src/models/representation.py`).
- **Q-Learning HR Policy Optimizer:** Tabular Q-Learning (`QLearningPolicyAgent` in `src/models/policy_rl.py`) mapping workforce states to optimal HR intervention strategies.
- **Dual XAI:** `TreeSHAP` (with native XGBoost `pred_contribs=True` fallback) and `LimeLocalExplainer` (`src/explainability/lime_explainer.py`).

### 3. Security & Role-Based Access Control (`src/serving/auth.py`, `src/serving/main.py`)
- `bcrypt` password hashing + HS256 JWT authentication with expiration and logout revocation.
- Sliding-window rate limiting on `/api/v1/auth/login` and `/api/v1/predict*`, restricted CORS (`ALLOWED_ORIGINS`), security headers, `.csv` (5 MB max) upload validation, and structured audit logging (`data/audit.log`).
- **4-Role Backend & UI RBAC:**

| Role | Demo Username | Visible Modules & Permissions |
| :--- | :--- | :--- |
| **HR Viewer** | `viewer` | Executive Dashboard, Talent Risk Matrix, Employee Directory, Risk Assessment (read-only), HR Recommendations |
| **HR Analyst** | `analyst` | + Fairness & Bias, Model Monitoring (read-only), Live Scoring (`/api/v1/predict`), Human Review |
| **HR Admin** | `hradmin` | + Data Management, CSV Export, CSV Upload & Validation, Model Version Approval |
| **Super Admin** | `superadmin` | All 8 modules + Security & Governance Audit Logs (`/api/v1/audit-logs`) |

---

## Quick Start (Local)

### 1. Install Dependencies
```powershell
python -m pip install -r requirements.txt
```

### 2. Generate Datasets & Train v2.0.0 Models (if `data/` is empty)
```powershell
python -m pipelines.workflow
```
*(Note: When external raw dataset URLs are unavailable, the ingestion pipeline generates deterministic synthetic fallback data, which is flagged in `/api/v1/data/quality` and the UI.)*

### 3. Start the FastAPI Server
```powershell
python -m uvicorn src.serving.main:app --host 0.0.0.0 --port 8000
```
Open **`http://localhost:8000`** (Swagger API docs at `http://localhost:8000/docs`).

---

## DevOps, Observability & CI/CD

- **Docker Compose Stack (API + MLflow + Prometheus + Grafana):**
  ```powershell
  docker compose -f docker/docker-compose.yml up -d --build
  ```
- **Health & Metrics Endpoints:** `/health`, `/ready`, and `/metrics` (Prometheus).
- **GitHub Actions (`.github/workflows/`):**
  - `ci.yml`: `ruff` lint, `pytest --cov=src`, and Docker `/health` & `/ready` smoke test.
  - `security.yml`: `pip-audit` and Trivy container vulnerability scan (`aquasecurity/trivy-action@v0.36.0`).
  - `cd.yml`: Multi-tag build & push to `ghcr.io`.
  - `mlops-drift.yml`: Scheduled KS/PSI drift check (`src/monitoring/drift.py`).
- **Kubernetes (`k8s/`):** `deployment.yaml`, `service.yaml`, and `hpa.yaml`.

See [DEVOPS.md](DEVOPS.md) and [MCA524_SYLLABUS_MAPPING.md](MCA524_SYLLABUS_MAPPING.md) for detailed DevOps and academic syllabus documentation.

---

## Running Tests

```powershell
python -m pytest -v
```
