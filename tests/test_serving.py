"""
Comprehensive API, RBAC, Security, and ML Serving Tests.
"""

from fastapi.testclient import TestClient
from src.serving.main import app, predictor_engine

client = TestClient(app)


def _login(username: str, password: str) -> str:
    resp = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()["access_token"]


def test_system_endpoints_and_security_headers():
    root = client.get("/")
    assert root.status_code == 200
    assert root.headers.get("X-Content-Type-Options") == "nosniff"
    assert root.headers.get("X-Frame-Options") == "DENY"

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "HEALTHY"

    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "READY"

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "talent_api_http_requests_total" in metrics.text


def test_unauthenticated_requests_rejected():
    assert client.get("/api/v1/dashboard/summary").status_code == 401
    assert client.get("/api/v1/employees").status_code == 401
    assert client.post("/api/v1/predict", json={}).status_code == 401
    assert client.get("/api/v1/employees/export").status_code == 401


def test_auth_login_invalid_and_logout_revocation():
    bad = client.post("/api/v1/auth/login", json={"username": "viewer", "password": "WrongPassword!"})
    assert bad.status_code == 401

    token = _login("viewer", "Viewer@2026!")
    me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["role"] == "HR_VIEWER"

    logout = client.post("/api/v1/auth/logout", headers={"Authorization": f"Bearer {token}"})
    assert logout.status_code == 200

    # Revoked token must be rejected
    after_logout = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert after_logout.status_code == 401


def test_rbac_enforcement_across_roles():
    viewer_token = _login("viewer", "Viewer@2026!")
    analyst_token = _login("analyst", "Analyst@2026!")
    hradmin_token = _login("hradmin", "HrAdmin@2026!")
    admin_token = _login("superadmin", "Admin@2026!")

    viewer_hdr = {"Authorization": f"Bearer {viewer_token}"}
    analyst_hdr = {"Authorization": f"Bearer {analyst_token}"}
    hradmin_hdr = {"Authorization": f"Bearer {hradmin_token}"}
    admin_hdr = {"Authorization": f"Bearer {admin_token}"}

    # Viewer can read dashboard & matrix, but NOT fairness, models, data quality, predict, export, or audit logs
    assert client.get("/api/v1/dashboard/summary", headers=viewer_hdr).status_code == 200
    assert client.get("/api/v1/matrix", headers=viewer_hdr).status_code == 200
    assert client.get("/api/v1/fairness", headers=viewer_hdr).status_code == 403
    assert client.get("/api/v1/models", headers=viewer_hdr).status_code == 403
    assert client.get("/api/v1/data/quality", headers=viewer_hdr).status_code == 403

    sample_payload = {
        "employee_id": "TEST_EMP_99",
        "department": "R&D",
        "gender": "Female",
        "age": 30,
        "education_level": 3,
        "tenure_years": 5.0,
        "years_since_promotion": 2.5,
        "num_trainings_last_year": 2,
        "performance_rating": 3.5,
        "kpi_met_above_80": 1,
        "awards_won": 0,
        "overtime_status": 1,
        "satisfaction_score": 2.5,
        "monthly_income": 6200.0,
        "stock_option_level": 1,
    }
    assert client.post("/api/v1/predict", json=sample_payload, headers=viewer_hdr).status_code == 403
    assert client.get("/api/v1/employees/export", headers=viewer_hdr).status_code == 403
    assert client.get("/api/v1/audit-logs", headers=viewer_hdr).status_code == 403

    # Analyst can predict, read fairness & models, but cannot export, approve models, view data quality, or audit logs
    pred = client.post("/api/v1/predict", json=sample_payload, headers=analyst_hdr)
    assert pred.status_code == 200
    data = pred.json()
    assert 0.0 <= data["attrition_risk_score"] <= 1.0
    assert 0.0 <= data["promotion_readiness_score"] <= 1.0
    assert isinstance(data["top_attrition_drivers"], list)
    assert client.get("/api/v1/fairness", headers=analyst_hdr).status_code == 200
    assert client.get("/api/v1/models", headers=analyst_hdr).status_code == 200
    assert client.get("/api/v1/data/quality", headers=analyst_hdr).status_code == 403
    assert client.get("/api/v1/employees/export", headers=analyst_hdr).status_code == 403
    assert client.post(
        "/api/v1/models/attrition/approve",
        json={"approval_status": "APPROVED"},
        headers=analyst_hdr,
    ).status_code == 403

    # HR Admin can export CSV, view data quality, approve models, but NOT read system audit logs
    assert client.get("/api/v1/data/quality", headers=hradmin_hdr).status_code == 200
    assert client.get("/api/v1/employees/export", headers=hradmin_hdr).status_code == 200
    assert client.get("/api/v1/audit-logs", headers=hradmin_hdr).status_code == 403

    # Super Admin has full access including audit logs
    exp = client.get("/api/v1/employees/export", headers=admin_hdr)
    assert exp.status_code == 200
    assert "text/csv" in exp.headers.get("content-type", "")
    assert client.post(
        "/api/v1/models/attrition/approve",
        json={"approval_status": "APPROVED", "notes": "Test approval"},
        headers=admin_hdr,
    ).status_code == 200
    assert client.get("/api/v1/audit-logs", headers=admin_hdr).status_code == 200


def test_ml_protected_attributes_excluded_and_upload_validation():
    # Protected attributes must not be in trained predictive feature names
    assert predictor_engine is not None
    assert "age" not in predictor_engine.feature_names
    assert not any(f.startswith("gender_") for f in predictor_engine.feature_names)

    admin_token = _login("superadmin", "Admin@2026!")
    admin_hdr = {"Authorization": f"Bearer {admin_token}"}

    # Reject non-CSV file upload
    bad_upload = client.post(
        "/api/v1/data/upload",
        files={"file": ("payload.pkl", b"not-a-csv", "application/octet-stream")},
        headers=admin_hdr,
    )
    assert bad_upload.status_code == 400
