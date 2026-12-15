"""
FastAPI Serving Module
Exposes authenticated, role-guarded RESTful endpoints for talent scoring,
executive analytics, 2x2 matrix, fairness monitoring, model governance, and data management.
"""

import csv
import io
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from src.features.store import DATA_DIR
from src.ingestion.validator import DataValidator, UNIFIED_REQUIRED_COLUMNS
from src.models.matrix import TalentMatrixEngine
from src.models.policy_rl import QLearningPolicyAgent
from src.models.representation import WorkforceAutoencoder, train_regularized_mlp_benchmark
from src.explainability.lime_explainer import LimeLocalExplainer
from src.serving.auth import (
    ROLE_HR_ADMIN,
    ROLE_HR_ANALYST,
    ROLE_HR_VIEWER,
    ROLE_PERMISSIONS,
    ROLE_SUPER_ADMIN,
    authenticate_user,
    check_rate_limit,
    create_access_token,
    get_current_user,
    read_audit_events,
    require_roles,
    revoke_token,
    write_audit_event,
)
from src.serving.predictor import TalentPredictorEngine
from src.serving.schemas import (
    BatchEmployeeProfileRequest,
    BatchTalentScoreResponse,
    EmployeeProfileRequest,
    LoginRequest,
    ModelApprovalRequest,
    ReviewUpdateRequest,
    TalentScoreResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
REVIEWS_FILE = DATA_DIR.parent / "employee_reviews.json"
INGESTION_HISTORY_FILE = DATA_DIR.parent / "ingestion_history.json"
MODEL_GOVERNANCE_FILE = DATA_DIR.parent / "model_governance.json"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB

predictor_engine: Optional[TalentPredictorEngine] = None
_SCORED_CACHE: Dict[str, Any] = {"mtime": None, "df": None}
_INTELLIGENCE_CACHE: Dict[str, Any] = {}


def _load_master_df() -> pd.DataFrame:
    """Load unified master dataset from parquet or CSV."""
    parquet_path = DATA_DIR / "unified_master.parquet"
    csv_path = DATA_DIR / "unified_master.csv"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError("Master dataset not found.")


def _get_scored_master_df() -> pd.DataFrame:
    """Compute and cache model predictions across the master dataset."""
    if predictor_engine is None or predictor_engine.attrition_model is None or predictor_engine.promotion_model is None:
        raise RuntimeError("Prediction models are not loaded.")

    parquet_path = DATA_DIR / "unified_master.parquet"
    csv_path = DATA_DIR / "unified_master.csv"
    target_path = parquet_path if parquet_path.exists() else csv_path
    if not target_path.exists():
        raise FileNotFoundError("Master dataset not found.")

    mtime = target_path.stat().st_mtime
    if _SCORED_CACHE["df"] is not None and _SCORED_CACHE["mtime"] == mtime:
        return _SCORED_CACHE["df"]

    df = _load_master_df()
    X_trans = predictor_engine.feature_store.get_serving_features(df)
    p_attr = predictor_engine.attrition_model.predict_proba(X_trans)[:, 1]
    p_promo = predictor_engine.promotion_model.predict_proba(X_trans)[:, 1]

    df_scored = df.copy()
    df_scored["attrition_probability"] = np.round(p_attr, 4)
    df_scored["promotion_probability"] = np.round(p_promo, 4)

    quadrants: List[str] = []
    priorities: List[str] = []
    action_codes: List[str] = []
    for pa, pp in zip(p_attr, p_promo):
        m = TalentMatrixEngine.evaluate_quadrant(float(pa), float(pp))
        quadrants.append(m["quadrant"])
        priorities.append(m["priority_level"])
        action_codes.append(m["action_code"])

    df_scored["quadrant"] = quadrants
    df_scored["priority_level"] = priorities
    df_scored["action_code"] = action_codes

    _SCORED_CACHE["mtime"] = mtime
    _SCORED_CACHE["df"] = df_scored
    return df_scored


def _load_json_store(path: Path, default: Any) -> Any:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def _save_json_store(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler initializing predictor engine on app startup."""
    global predictor_engine
    logger.info("Initializing Talent Predictor Engine...")
    predictor_engine = TalentPredictorEngine()
    yield


app = FastAPI(
    title="Talent Risk Scoring System API",
    description="Enterprise HR Workforce Analytics Engine for Attrition Risk, Promotion Readiness, and 2x2 Talent Matrix.",
    version="2.0.0",
    lifespan=lifespan,
)

try:
    predictor_engine = TalentPredictorEngine()
except Exception as err:
    logger.warning("Eager load warning: %s", str(err))

allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000")
ALLOWED_ORIGINS = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

HTTP_REQUESTS_TOTAL = Counter(
    "talent_api_http_requests_total",
    "Total HTTP requests processed by the Talent Risk API",
    ["method", "path", "status_code"],
)
HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "talent_api_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
)
PREDICTIONS_TOTAL = Counter(
    "talent_predictions_total",
    "Total employee talent predictions by 2x2 matrix quadrant",
    ["quadrant", "mode"],
)


@app.middleware("http")
async def security_and_metrics_middleware(request: Request, call_next):
    """Attach security headers and record Prometheus HTTP metrics."""
    start = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start
    path = request.url.path

    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    if path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"

    if path != "/metrics":
        HTTP_REQUESTS_TOTAL.labels(request.method, path, str(response.status_code)).inc()
        HTTP_REQUEST_DURATION_SECONDS.labels(request.method, path).observe(duration)
    return response


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# System & Observability Endpoints
# ---------------------------------------------------------------------------

@app.get("/", tags=["Frontend UI"])
def serve_dashboard():
    """Serves the enterprise Talent Risk Scoring System dashboard."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"service": "Talent Risk Scoring System API", "status": "ONLINE", "docs_url": "/docs"}


@app.get("/health", tags=["System"])
def health_check() -> Dict[str, Any]:
    """Liveness probe confirming model artifacts are loaded."""
    if predictor_engine is None or predictor_engine.attrition_model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Predictor engine model artifacts not loaded.",
        )
    return {
        "status": "HEALTHY",
        "attrition_model_loaded": predictor_engine.attrition_model is not None,
        "promotion_model_loaded": predictor_engine.promotion_model is not None,
        "explainers_loaded": predictor_engine.attrition_explainer is not None,
    }


@app.get("/ready", tags=["System"])
def readiness_check() -> Dict[str, str]:
    """Readiness probe verifying both models are ready to serve traffic."""
    if predictor_engine is None or predictor_engine.attrition_model is None or predictor_engine.promotion_model is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Models not ready.")
    return {"status": "READY"}


@app.get("/metrics", tags=["System"], include_in_schema=False)
def prometheus_metrics() -> Response:
    """Expose Prometheus metrics in OpenMetrics/text format."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ---------------------------------------------------------------------------
# Authentication & Session Management
# ---------------------------------------------------------------------------

@app.post("/api/v1/auth/login", tags=["Authentication"])
def login(payload: LoginRequest, request: Request) -> Dict[str, Any]:
    """Authenticate user credentials and issue a signed JWT access token."""
    client_ip = request.client.host if request.client else "unknown"
    check_rate_limit(f"login:{client_ip}", max_requests=10, window_seconds=60)

    user = authenticate_user(payload.username, payload.password)
    if not user:
        write_audit_event("AUTH_LOGIN_FAILED", actor=payload.username, role="UNKNOWN", outcome="FAILURE")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password.")

    token_info = create_access_token(user["username"], user["role"], user["display_name"])
    write_audit_event("AUTH_LOGIN_SUCCESS", actor=user["username"], role=user["role"], outcome="SUCCESS")
    return {
        **token_info,
        "user": user,
    }


@app.post("/api/v1/auth/logout", tags=["Authentication"])
def logout(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, str]:
    """Revoke the active JWT token."""
    revoke_token(user["jti"], user["exp"])
    write_audit_event("AUTH_LOGOUT", actor=user["sub"], role=user["role"], outcome="SUCCESS")
    return {"status": "LOGGED_OUT"}


@app.get("/api/v1/auth/me", tags=["Authentication"])
def current_user_profile(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    """Return the authenticated user's identity, role, and UI capability permissions."""
    role = user["role"]
    return {
        "username": user["sub"],
        "display_name": user.get("name", user["sub"]),
        "role": role,
        "permissions": ROLE_PERMISSIONS.get(role, []),
    }


# ---------------------------------------------------------------------------
# Executive Dashboard & 2x2 Matrix
# ---------------------------------------------------------------------------

@app.get("/api/v1/dashboard/summary", tags=["Analytics"])
def get_dashboard_summary(
    user: Dict[str, Any] = Depends(require_roles(ROLE_SUPER_ADMIN, ROLE_HR_ADMIN, ROLE_HR_ANALYST, ROLE_HR_VIEWER)),
) -> Dict[str, Any]:
    """Return aggregated workforce risk metrics computed directly from backend predictions."""
    try:
        df = _get_scored_master_df()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Dataset not available. Upload a dataset in Data Management.")
    except Exception:
        logger.exception("Dashboard summary error")
        raise HTTPException(status_code=500, detail="Failed to compute dashboard summary.")

    total = len(df)
    high_attr = int((df["attrition_probability"] > 0.50).sum())
    high_promo = int((df["promotion_probability"] > 0.50).sum())
    urgent_count = int(((df["attrition_probability"] > 0.50) & (df["promotion_probability"] > 0.50)).sum())

    quadrant_counts = df["quadrant"].value_counts().to_dict()
    dept_stats = (
        df.groupby("department", as_index=False)
        .agg(
            count=("employee_id", "count"),
            avg_attrition=("attrition_probability", "mean"),
            avg_promotion=("promotion_probability", "mean"),
        )
        .sort_values("avg_attrition", ascending=False)
        .to_dict(orient="records")
    )
    for d in dept_stats:
        d["avg_attrition"] = round(float(d["avg_attrition"]), 4)
        d["avg_promotion"] = round(float(d["avg_promotion"]), 4)

    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.01]
    labels = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
    attr_hist = pd.cut(df["attrition_probability"], bins=bins, labels=labels, include_lowest=True).value_counts().reindex(labels, fill_value=0).to_dict()
    promo_hist = pd.cut(df["promotion_probability"], bins=bins, labels=labels, include_lowest=True).value_counts().reindex(labels, fill_value=0).to_dict()

    attr_meta = predictor_engine.attrition_meta if predictor_engine else {}
    promo_meta = predictor_engine.promotion_meta if predictor_engine else {}
    attr_fair = attr_meta.get("fairness_report", {}).get("overall_fairness_passed", True)
    promo_fair = promo_meta.get("fairness_report", {}).get("overall_fairness_passed", True)

    return {
        "total_employees": total,
        "high_attrition_count": high_attr,
        "high_promotion_count": high_promo,
        "immediate_review_count": urgent_count,
        "avg_attrition_risk": round(float(df["attrition_probability"].mean()), 4),
        "avg_promotion_readiness": round(float(df["promotion_probability"].mean()), 4),
        "model_version": attr_meta.get("model_version", "2.0.0"),
        "last_training_date": attr_meta.get("training_date"),
        "fairness_status": "PASSED" if (attr_fair and promo_fair) else "WARNING",
        "quadrant_counts": quadrant_counts,
        "department_comparison": dept_stats,
        "attrition_distribution": attr_hist,
        "promotion_distribution": promo_hist,
        "is_synthetic_dataset": True,
    }


@app.get("/api/v1/matrix", tags=["Analytics"])
def get_talent_matrix(
    department: Optional[str] = Query(None),
    risk_category: Optional[str] = Query(None),
    limit_per_quadrant: int = Query(25, ge=5, le=100),
    user: Dict[str, Any] = Depends(require_roles(ROLE_SUPER_ADMIN, ROLE_HR_ADMIN, ROLE_HR_ANALYST, ROLE_HR_VIEWER)),
) -> Dict[str, Any]:
    """Return 2x2 Talent Matrix counts and filtered employee summaries."""
    df = _get_scored_master_df()
    if department and department != "ALL":
        df = df[df["department"] == department]
    if risk_category and risk_category != "ALL":
        df = df[df["quadrant"] == risk_category]

    quadrants_meta = [
        {
            "key": TalentMatrixEngine.QUADRANT_RETAIN_URGENTLY,
            "priority": "CRITICAL",
            "rule": "Attrition > 50% AND Promotion > 50%",
        },
        {
            "key": TalentMatrixEngine.QUADRANT_INVEST_FAST_TRACK,
            "priority": "HIGH",
            "rule": "Attrition <= 50% AND Promotion > 50%",
        },
        {
            "key": TalentMatrixEngine.QUADRANT_MONITOR_ENGAGE,
            "priority": "MEDIUM",
            "rule": "Attrition > 50% AND Promotion <= 50%",
        },
        {
            "key": TalentMatrixEngine.QUADRANT_CORE_PERFORMER,
            "priority": "LOW",
            "rule": "Attrition <= 50% AND Promotion <= 50%",
        },
    ]

    quadrant_data: Dict[str, Any] = {}
    for q in quadrants_meta:
        sub = df[df["quadrant"] == q["key"]]
        items = (
            sub.sort_values("attrition_probability", ascending=False)
            .head(limit_per_quadrant)[
                ["employee_id", "department", "tenure_years", "attrition_probability", "promotion_probability", "priority_level"]
            ]
            .to_dict(orient="records")
        )
        quadrant_data[q["key"]] = {
            "count": int(len(sub)),
            "priority": q["priority"],
            "rule": q["rule"],
            "employees": items,
        }

    return {
        "thresholds": {"attrition": 0.50, "promotion": 0.50},
        "disclaimer": "Quadrant assignments are model-based screening categories for HR prioritization, not employment decisions.",
        "total_filtered": int(len(df)),
        "quadrants": quadrant_data,
    }


# ---------------------------------------------------------------------------
# Employee Directory, Assessment & Human Review
# ---------------------------------------------------------------------------

@app.get("/api/v1/employees", tags=["Employees"])
def list_employees(
    search: Optional[str] = Query(None, max_length=64),
    department: Optional[str] = Query(None),
    quadrant: Optional[str] = Query(None),
    sort_by: str = Query("attrition_probability", pattern="^(employee_id|department|tenure_years|attrition_probability|promotion_probability)$"),
    sort_dir: str = Query("desc", pattern="^(asc|desc)$"),
    limit: int = Query(25, ge=1, le=200),
    offset: int = Query(0, ge=0),
    user: Dict[str, Any] = Depends(require_roles(ROLE_SUPER_ADMIN, ROLE_HR_ADMIN, ROLE_HR_ANALYST, ROLE_HR_VIEWER)),
) -> Dict[str, Any]:
    """Paginated, searchable, and sortable employee directory with PII protection."""
    df = _get_scored_master_df()
    if department and department != "ALL":
        df = df[df["department"] == department]
    if quadrant and quadrant != "ALL":
        df = df[df["quadrant"] == quadrant]
    if search:
        q = search.strip().lower()
        df = df[df["employee_id"].astype(str).str.lower().str.contains(q, regex=False)]

    ascending = sort_dir == "asc"
    df = df.sort_values(sort_by, ascending=ascending)
    total = int(len(df))
    sliced = df.iloc[offset : offset + limit]

    reviews = _load_json_store(REVIEWS_FILE, {})
    records = []
    for _, row in sliced.iterrows():
        emp_id = str(row["employee_id"])
        rev = reviews.get(emp_id, {})
        records.append({
            "employee_id": emp_id,
            "department": row["department"],
            "tenure_years": float(row["tenure_years"]),
            "performance_rating": float(row["performance_rating"]),
            "attrition_probability": float(row["attrition_probability"]),
            "promotion_probability": float(row["promotion_probability"]),
            "quadrant": row["quadrant"],
            "priority_level": row["priority_level"],
            "review_status": rev.get("review_status", "PENDING_REVIEW"),
            "assessment_date": (predictor_engine.attrition_meta.get("training_date") if predictor_engine else None),
        })

    return {"total": total, "limit": limit, "offset": offset, "records": records}


@app.get("/api/v1/employees/export", tags=["Employees"])
def export_employees_csv(
    department: Optional[str] = Query(None),
    quadrant: Optional[str] = Query(None),
    user: Dict[str, Any] = Depends(require_roles(ROLE_SUPER_ADMIN, ROLE_HR_ADMIN)),
):
    """Authorized CSV export of pseudonymized employee risk classifications."""
    df = _get_scored_master_df()
    if department and department != "ALL":
        df = df[df["department"] == department]
    if quadrant and quadrant != "ALL":
        df = df[df["quadrant"] == quadrant]

    export_cols = [
        "employee_id",
        "department",
        "tenure_years",
        "attrition_probability",
        "promotion_probability",
        "quadrant",
        "priority_level",
    ]
    buf = io.StringIO()
    df[export_cols].to_csv(buf, index=False, quoting=csv.QUOTE_MINIMAL)
    buf.seek(0)

    write_audit_event(
        "EMPLOYEE_CSV_EXPORT",
        actor=user["sub"],
        role=user["role"],
        outcome="SUCCESS",
        details={"row_count": int(len(df)), "department": department or "ALL"},
    )
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=talent_risk_export.csv"},
    )


@app.get("/api/v1/employees/{employee_id}", tags=["Employees"])
def get_employee_assessment(
    employee_id: str,
    user: Dict[str, Any] = Depends(require_roles(ROLE_SUPER_ADMIN, ROLE_HR_ADMIN, ROLE_HR_ANALYST, ROLE_HR_VIEWER)),
) -> Dict[str, Any]:
    """Return full model assessment, SHAP drivers, and human review status for a single employee."""
    df = _get_scored_master_df()
    match = df[df["employee_id"].astype(str).str.lower() == employee_id.strip().lower()]
    if match.empty:
        raise HTTPException(status_code=404, detail="Employee record not found.")

    row = match.iloc[0]
    profile = EmployeeProfileRequest(
        employee_id=str(row["employee_id"]),
        department=str(row["department"]),
        gender=str(row.get("gender", "Female")),
        age=int(row.get("age", 30)),
        education_level=int(row["education_level"]),
        tenure_years=float(row["tenure_years"]),
        years_since_promotion=float(row["years_since_promotion"]),
        num_trainings_last_year=int(row["num_trainings_last_year"]),
        performance_rating=float(row["performance_rating"]),
        kpi_met_above_80=int(row["kpi_met_above_80"]),
        awards_won=int(row["awards_won"]),
        overtime_status=int(row["overtime_status"]),
        satisfaction_score=float(row["satisfaction_score"]),
        monthly_income=float(row["monthly_income"]),
        stock_option_level=int(row["stock_option_level"]),
    )
    score_res = predictor_engine.predict_single(profile)
    reviews = _load_json_store(REVIEWS_FILE, {})
    rev = reviews.get(profile.employee_id, {"review_status": "PENDING_REVIEW", "reviewer_notes": "", "reviewed_by": None, "reviewed_at": None})

    # Dual XAI (LIME local surrogate alongside SHAP - MCA524-5 Unit 3)
    df_single = pd.DataFrame([profile.model_dump()])
    X_single = predictor_engine.feature_store.get_serving_features(df_single)
    lime_exp = LimeLocalExplainer(predictor_engine.feature_names)
    lime_attr = lime_exp.explain_instance(X_single, predictor_engine.attrition_model.predict_proba, top_k=3)

    return {
        "assessment": score_res.model_dump(),
        "lime_attrition_drivers": lime_attr,
        "indicators": {
            "department": profile.department,
            "education_level": profile.education_level,
            "tenure_years": profile.tenure_years,
            "years_since_promotion": profile.years_since_promotion,
            "num_trainings_last_year": profile.num_trainings_last_year,
            "performance_rating": profile.performance_rating,
            "kpi_met_above_80": profile.kpi_met_above_80,
            "awards_won": profile.awards_won,
            "overtime_status": profile.overtime_status,
            "satisfaction_score": profile.satisfaction_score,
            "stock_option_level": profile.stock_option_level,
        },
        "model_version": predictor_engine.attrition_meta.get("model_version", "2.0.0"),
        "assessment_timestamp": datetime.now(timezone.utc).isoformat(),
        "disclaimer": "Probability scores are statistical model estimates for decision support, not certainty or automated employment decisions.",
        "human_review": rev,
    }


@app.post("/api/v1/employees/{employee_id}/review", tags=["Employees"])
def update_employee_review(
    employee_id: str,
    payload: ReviewUpdateRequest,
    user: Dict[str, Any] = Depends(require_roles(ROLE_SUPER_ADMIN, ROLE_HR_ADMIN, ROLE_HR_ANALYST)),
) -> Dict[str, Any]:
    """Record human-in-the-loop HR review status and notes for an employee."""
    reviews = _load_json_store(REVIEWS_FILE, {})
    reviews[employee_id] = {
        "review_status": payload.review_status,
        "reviewer_notes": payload.reviewer_notes,
        "reviewed_by": user["sub"],
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_json_store(REVIEWS_FILE, reviews)
    write_audit_event("EMPLOYEE_REVIEW_UPDATED", actor=user["sub"], role=user["role"], outcome="SUCCESS", details={"employee_id": employee_id, "status": payload.review_status})
    return reviews[employee_id]


# ---------------------------------------------------------------------------
# Scoring Endpoints (Protected & Rate-Limited)
# ---------------------------------------------------------------------------

@app.post("/api/v1/predict", response_model=TalentScoreResponse, tags=["Scoring"])
def predict_single_v1(
    profile: EmployeeProfileRequest,
    request: Request,
    user: Dict[str, Any] = Depends(require_roles(ROLE_SUPER_ADMIN, ROLE_HR_ADMIN, ROLE_HR_ANALYST)),
) -> TalentScoreResponse:
    """Predict Attrition Risk, Promotion Readiness, SHAP drivers, and 2x2 Matrix quadrant."""
    check_rate_limit(f"predict:{user['sub']}", max_requests=60, window_seconds=60)
    if predictor_engine is None:
        raise HTTPException(status_code=503, detail="Predictor engine unavailable.")
    try:
        res = predictor_engine.predict_single(profile)
        PREDICTIONS_TOTAL.labels(quadrant=res.quadrant, mode="single").inc()
        write_audit_event("SINGLE_PREDICTION", actor=user["sub"], role=user["role"], outcome="SUCCESS", details={"employee_id": profile.employee_id})
        return res
    except Exception:
        logger.exception("Single prediction failure")
        raise HTTPException(status_code=500, detail="Prediction processing failed.")


@app.post("/api/v1/predict/batch", response_model=BatchTalentScoreResponse, tags=["Scoring"])
def predict_batch_v1(
    batch: BatchEmployeeProfileRequest,
    user: Dict[str, Any] = Depends(require_roles(ROLE_SUPER_ADMIN, ROLE_HR_ADMIN, ROLE_HR_ANALYST)),
) -> BatchTalentScoreResponse:
    """Process bounded batch scoring (max 100 profiles)."""
    check_rate_limit(f"batch:{user['sub']}", max_requests=10, window_seconds=60)
    if predictor_engine is None:
        raise HTTPException(status_code=503, detail="Predictor engine unavailable.")
    try:
        predictions = predictor_engine.predict_batch(batch.employees)
        for pred in predictions:
            PREDICTIONS_TOTAL.labels(quadrant=pred.quadrant, mode="batch").inc()
        write_audit_event("BATCH_PREDICTION", actor=user["sub"], role=user["role"], outcome="SUCCESS", details={"count": len(predictions)})
        return BatchTalentScoreResponse(total_processed=len(predictions), predictions=predictions)
    except Exception:
        logger.exception("Batch prediction failure")
        raise HTTPException(status_code=500, detail="Batch prediction processing failed.")


# ---------------------------------------------------------------------------
# Fairness, Model Governance, Data Management, and Audit Logs
# ---------------------------------------------------------------------------

@app.get("/api/v1/fairness", tags=["Governance"])
def get_fairness_reports(
    user: Dict[str, Any] = Depends(require_roles(ROLE_SUPER_ADMIN, ROLE_HR_ADMIN, ROLE_HR_ANALYST)),
) -> Dict[str, Any]:
    """Return actual fairness audit reports generated during model evaluation."""
    if predictor_engine is None:
        raise HTTPException(status_code=503, detail="Predictor engine unavailable.")
    return {
        "disparate_impact_threshold": 0.80,
        "protected_attributes_in_training": False,
        "attrition_fairness": predictor_engine.attrition_meta.get("fairness_report", {}),
        "promotion_fairness": predictor_engine.promotion_meta.get("fairness_report", {}),
    }


@app.get("/api/v1/models", tags=["Governance"])
def get_model_governance(
    user: Dict[str, Any] = Depends(require_roles(ROLE_SUPER_ADMIN, ROLE_HR_ADMIN, ROLE_HR_ANALYST)),
) -> Dict[str, Any]:
    """Return real evaluation metrics, calibration scores, MLflow refs, and approval state."""
    if predictor_engine is None:
        raise HTTPException(status_code=503, detail="Predictor engine unavailable.")

    gov = _load_json_store(MODEL_GOVERNANCE_FILE, {})
    attr_meta = predictor_engine.attrition_meta
    promo_meta = predictor_engine.promotion_meta

    return {
        "models": [
            {
                "key": "attrition",
                "name": "Employee Attrition Risk (XGBoost + Platt Calibration)",
                "version": attr_meta.get("model_version", "2.0.0"),
                "feature_version": attr_meta.get("feature_version", "v2.0.0"),
                "training_date": attr_meta.get("training_date"),
                "calibrated": attr_meta.get("calibrated", False),
                "mlflow_run_id": attr_meta.get("mlflow_run_id") or "local-offline-run",
                "metrics": attr_meta.get("metrics", {}),
                "approval_status": gov.get("attrition", {}).get("approval_status", attr_meta.get("approval_status", "APPROVED")),
                "approved_by": gov.get("attrition", {}).get("approved_by"),
                "approved_at": gov.get("attrition", {}).get("approved_at"),
            },
            {
                "key": "promotion",
                "name": "Promotion Readiness (XGBoost + Platt Calibration)",
                "version": promo_meta.get("model_version", "2.0.0"),
                "feature_version": promo_meta.get("feature_version", "v2.0.0"),
                "training_date": promo_meta.get("training_date"),
                "calibrated": promo_meta.get("calibrated", False),
                "mlflow_run_id": promo_meta.get("mlflow_run_id") or "local-offline-run",
                "metrics": promo_meta.get("metrics", {}),
                "approval_status": gov.get("promotion", {}).get("approval_status", promo_meta.get("approval_status", "APPROVED")),
                "approved_by": gov.get("promotion", {}).get("approved_by"),
                "approved_at": gov.get("promotion", {}).get("approved_at"),
            },
        ]
    }


@app.post("/api/v1/models/{model_key}/approve", tags=["Governance"])
def approve_model_version(
    model_key: str,
    payload: ModelApprovalRequest,
    user: Dict[str, Any] = Depends(require_roles(ROLE_SUPER_ADMIN, ROLE_HR_ADMIN)),
) -> Dict[str, Any]:
    """Authorized administrator approval/rejection of a trained model version."""
    if model_key not in ("attrition", "promotion"):
        raise HTTPException(status_code=404, detail="Unknown model key.")
    gov = _load_json_store(MODEL_GOVERNANCE_FILE, {})
    gov[model_key] = {
        "approval_status": payload.approval_status,
        "notes": payload.notes,
        "approved_by": user["sub"],
        "approved_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_json_store(MODEL_GOVERNANCE_FILE, gov)
    write_audit_event("MODEL_GOVERNANCE_UPDATE", actor=user["sub"], role=user["role"], outcome="SUCCESS", details={"model": model_key, "status": payload.approval_status})
    return gov[model_key]


@app.get("/api/v1/data/quality", tags=["Data Management"])
def get_data_quality_report(
    user: Dict[str, Any] = Depends(require_roles(ROLE_SUPER_ADMIN, ROLE_HR_ADMIN)),
) -> Dict[str, Any]:
    """Return real data quality, missing-value, duplicate, and provenance metadata."""
    df = _load_master_df()
    missing_counts = {col: int(df[col].isna().sum()) for col in UNIFIED_REQUIRED_COLUMNS if col in df.columns}
    duplicate_ids = int(df["employee_id"].duplicated().sum()) if "employee_id" in df.columns else 0
    schema_ok, schema_issues = DataValidator.validate_unified_schema(df)
    history = _load_json_store(INGESTION_HISTORY_FILE, [])

    return {
        "total_records": int(len(df)),
        "schema_valid": schema_ok,
        "schema_issues": schema_issues,
        "duplicate_employee_ids": duplicate_ids,
        "missing_values_by_column": missing_counts,
        "is_synthetic": True,
        "provenance_note": "Current dataset was generated/mapped via synthetic fallback and must not be presented as real employee records.",
        "ingestion_history": history,
    }


@app.post("/api/v1/data/upload", tags=["Data Management"])
async def upload_validated_dataset(
    file: UploadFile = File(...),
    user: Dict[str, Any] = Depends(require_roles(ROLE_SUPER_ADMIN, ROLE_HR_ADMIN)),
) -> Dict[str, Any]:
    """Validate and ingest an uploaded CSV dataset into the unified schema."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are permitted.")

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 5 MB limit.")

    try:
        df_uploaded = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception:
        raise HTTPException(status_code=400, detail="Unable to parse CSV file.")

    valid, issues = DataValidator.validate_unified_schema(df_uploaded)
    if not valid:
        raise HTTPException(status_code=422, detail=f"Schema validation failed: {issues}")

    history = _load_json_store(INGESTION_HISTORY_FILE, [])
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filename": Path(file.filename).name,
        "records": int(len(df_uploaded)),
        "uploaded_by": user["sub"],
        "status": "VALIDATED",
    }
    history.insert(0, entry)
    _save_json_store(INGESTION_HISTORY_FILE, history[:20])
    write_audit_event("DATASET_UPLOAD_VALIDATED", actor=user["sub"], role=user["role"], outcome="SUCCESS", details={"records": int(len(df_uploaded))})
    return entry


@app.get("/api/v1/audit-logs", tags=["Governance"])
def get_audit_logs(
    limit: int = Query(50, ge=1, le=200),
    user: Dict[str, Any] = Depends(require_roles(ROLE_SUPER_ADMIN)),
) -> Dict[str, Any]:
    """Return recent security and governance audit log events."""
    return {"events": read_audit_events(limit=limit)}


@app.get("/api/v1/intelligence/overview", tags=["Applied Machine Intelligence"])
def get_applied_intelligence_overview(
    user: Dict[str, Any] = Depends(require_roles(ROLE_SUPER_ADMIN, ROLE_HR_ADMIN, ROLE_HR_ANALYST)),
) -> Dict[str, Any]:
    """
    Return MCA524-5 syllabus-aligned ML modules:
    - Unit 1: Q-Learning HR Policy & Autoencoder 4D Latent Space Anomaly Detection
    - Unit 2: Regularized Deep MLPClassifier vs Calibrated XGBoost Benchmark
    """
    if _INTELLIGENCE_CACHE.get("payload"):
        return _INTELLIGENCE_CACHE["payload"]

    attr_path = DATA_DIR / "unified_attrition.parquet"
    if not attr_path.exists():
        raise HTTPException(status_code=404, detail="Attrition dataset not found.")

    df_attr = pd.read_parquet(attr_path)
    X_attr = predictor_engine.feature_store.get_serving_features(df_attr)
    y_attr = df_attr["target_attrition"].astype(int).values

    # Unit 1: Autoencoder latent representation & anomaly detection
    ae = WorkforceAutoencoder(latent_dim=4).fit(X_attr)
    sample_anomaly = ae.score_anomaly(X_attr[0])
    recon_errors = ae.reconstruction_error(X_attr)
    anomaly_count = int((recon_errors > ae.threshold_95_).sum())

    # Unit 2: Regularized Deep MLP benchmark
    _, mlp_metrics = train_regularized_mlp_benchmark(X_attr, y_attr)

    # Unit 1: Q-Learning optimal policy
    rl_agent = QLearningPolicyAgent()

    payload = {
        "autoencoder": {
            "architecture": "20 -> 12 -> 4 (Latent) -> 12 -> 20",
            "threshold_p95_mse": round(ae.threshold_95_, 4),
            "flagged_anomalies_count": anomaly_count,
            "total_evaluated": int(len(X_attr)),
            "sample_profile_encoding": sample_anomaly,
        },
        "deep_mlp_benchmark": {
            "architecture": "MLPClassifier(64, 32, alpha=0.01, early_stopping=True)",
            "mlp_metrics": mlp_metrics,
            "xgboost_metrics": predictor_engine.attrition_meta.get("metrics", {}),
        },
        "q_learning_policy": rl_agent.get_policy_summary(),
    }
    _INTELLIGENCE_CACHE["payload"] = payload
    return payload
