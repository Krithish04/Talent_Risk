"""
Enterprise Authentication, RBAC, Rate Limiting, and Audit Logging Module
Provides bcrypt password hashing, HS256 JWT session management, token revocation,
role-based access control, and security audit logging.
"""

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set

import bcrypt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

logger = logging.getLogger(__name__)

# Roles ordered by privilege
ROLE_SUPER_ADMIN = "SUPER_ADMIN"
ROLE_HR_ADMIN = "HR_ADMIN"
ROLE_HR_ANALYST = "HR_ANALYST"
ROLE_HR_VIEWER = "HR_VIEWER"

ALL_ROLES = {ROLE_SUPER_ADMIN, ROLE_HR_ADMIN, ROLE_HR_ANALYST, ROLE_HR_VIEWER}

ROLE_PERMISSIONS: Dict[str, List[str]] = {
    ROLE_HR_VIEWER: ["dashboard", "matrix", "directory", "assessment_read", "recommendations"],
    ROLE_HR_ANALYST: [
        "dashboard", "matrix", "directory", "assessment_read", "recommendations",
        "predict", "review", "fairness", "models_read", "intelligence",
    ],
    ROLE_HR_ADMIN: [
        "dashboard", "matrix", "directory", "assessment_read", "recommendations",
        "predict", "review", "fairness", "models_read", "intelligence",
        "export", "models_approve", "data_read", "data_upload",
    ],
    ROLE_SUPER_ADMIN: [
        "dashboard", "matrix", "directory", "assessment_read", "recommendations",
        "predict", "review", "fairness", "models_read", "intelligence",
        "export", "models_approve", "data_read", "data_upload", "audit_logs",
    ],
}

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
USERS_FILE = DATA_DIR / "auth_users.json"
AUDIT_LOG_FILE = DATA_DIR / "audit.log"

APP_ENV = os.getenv("APP_ENV", "development").lower()
TOKEN_TTL_SECONDS = int(os.getenv("TALENT_JWT_TTL_SECONDS", "3600"))

_raw_secret = os.getenv("TALENT_JWT_SECRET")
if not _raw_secret:
    if APP_ENV == "production":
        raise RuntimeError("TALENT_JWT_SECRET must be set when APP_ENV=production.")
    # Ephemeral per-process secret for local development
    _raw_secret = secrets.token_urlsafe(32)
    logger.warning("TALENT_JWT_SECRET not set; using ephemeral development signing key.")

JWT_SECRET: bytes = _raw_secret.encode("utf-8")

# In-memory revoked JWT IDs (jti -> exp)
_REVOKED_TOKENS: Dict[str, float] = {}

# Sliding-window rate limiter store: key -> deque[timestamps]
_RATE_LIMIT_BUCKETS: Dict[str, deque] = defaultdict(deque)

bearer_scheme = HTTPBearer(auto_error=False)


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(plain_password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a bcrypt hash."""
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def create_access_token(username: str, role: str, display_name: str) -> Dict[str, Any]:
    """Create a signed HS256 JWT access token with expiration and unique jti."""
    now = int(time.time())
    exp = now + TOKEN_TTL_SECONDS
    jti = uuid.uuid4().hex

    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": username,
        "role": role,
        "name": display_name,
        "iat": now,
        "exp": exp,
        "jti": jti,
    }

    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(JWT_SECRET, signing_input, hashlib.sha256).digest()
    token = f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"
    return {"access_token": token, "token_type": "bearer", "expires_in": TOKEN_TTL_SECONDS, "jti": jti}


def decode_access_token(token: str) -> Dict[str, Any]:
    """Verify HS256 JWT signature, expiration, and revocation status."""
    try:
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("Malformed token")
        header_b64, payload_b64, sig_b64 = parts
        header = json.loads(_b64url_decode(header_b64))
        if header.get("alg") != "HS256":
            raise ValueError("Unsupported algorithm")

        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(JWT_SECRET, signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, actual_sig):
            raise ValueError("Invalid signature")

        payload = json.loads(_b64url_decode(payload_b64))
        now = time.time()
        if payload.get("exp", 0) < now:
            raise ValueError("Token expired")

        jti = payload.get("jti")
        if not jti or jti in _REVOKED_TOKENS:
            raise ValueError("Token revoked")

        return payload
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def revoke_token(jti: str, exp: float) -> None:
    """Revoke a JWT ID and prune expired entries."""
    now = time.time()
    expired_keys = [k for k, v in _REVOKED_TOKENS.items() if v < now]
    for k in expired_keys:
        _REVOKED_TOKENS.pop(k, None)
    _REVOKED_TOKENS[jti] = exp


def check_rate_limit(bucket_key: str, max_requests: int, window_seconds: int) -> None:
    """Enforce a sliding-window rate limit; raises 429 when exceeded."""
    now = time.monotonic()
    q = _RATE_LIMIT_BUCKETS[bucket_key]
    cutoff = now - window_seconds
    while q and q[0] < cutoff:
        q.popleft()
    if len(q) >= max_requests:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry shortly.",
        )
    q.append(now)


def write_audit_event(
    event_type: str,
    actor: str,
    role: str,
    outcome: str,
    details: Optional[Dict[str, Any]] = None,
) -> None:
    """Append a structured security/audit event without logging secrets or PII."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "actor": actor,
        "role": role,
        "outcome": outcome,
        "details": details or {},
    }
    try:
        with open(AUDIT_LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except Exception as exc:
        logger.warning("Failed to write audit log: %s", str(exc))


def read_audit_events(limit: int = 100) -> List[Dict[str, Any]]:
    """Read the most recent audit log entries."""
    if not AUDIT_LOG_FILE.exists():
        return []
    lines = AUDIT_LOG_FILE.read_text(encoding="utf-8").splitlines()
    events: List[Dict[str, Any]] = []
    for line in lines[-limit:]:
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(events))


def _ensure_users_store() -> Dict[str, Dict[str, Any]]:
    """Load user store from disk; initialize default evaluation accounts in dev only."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if USERS_FILE.exists():
        return json.loads(USERS_FILE.read_text(encoding="utf-8"))

    if APP_ENV == "production":
        raise RuntimeError("User store data/auth_users.json must be provisioned in production.")

    default_users = {
        "superadmin": {
            "username": "superadmin",
            "display_name": "System Administrator",
            "role": ROLE_SUPER_ADMIN,
            "password_hash": hash_password(os.getenv("DEV_SUPERADMIN_PASSWORD", "Admin@2026!")),
            "active": True,
        },
        "hradmin": {
            "username": "hradmin",
            "display_name": "HR Operations Lead",
            "role": ROLE_HR_ADMIN,
            "password_hash": hash_password(os.getenv("DEV_HRADMIN_PASSWORD", "HrAdmin@2026!")),
            "active": True,
        },
        "analyst": {
            "username": "analyst",
            "display_name": "People Analytics Specialist",
            "role": ROLE_HR_ANALYST,
            "password_hash": hash_password(os.getenv("DEV_ANALYST_PASSWORD", "Analyst@2026!")),
            "active": True,
        },
        "viewer": {
            "username": "viewer",
            "display_name": "HR Stakeholder",
            "role": ROLE_HR_VIEWER,
            "password_hash": hash_password(os.getenv("DEV_VIEWER_PASSWORD", "Viewer@2026!")),
            "active": True,
        },
    }
    USERS_FILE.write_text(json.dumps(default_users, indent=2), encoding="utf-8")
    return default_users


def authenticate_user(username: str, password: str) -> Optional[Dict[str, Any]]:
    """Validate username and password against bcrypt hashes."""
    users = _ensure_users_store()
    user = users.get(username.strip().lower())
    if not user or not user.get("active", True):
        return None
    if not verify_password(password, user["password_hash"]):
        return None
    return {
        "username": user["username"],
        "display_name": user["display_name"],
        "role": user["role"],
    }


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> Dict[str, Any]:
    """FastAPI dependency extracting and validating the current authenticated user."""
    if not credentials or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return decode_access_token(credentials.credentials)


def require_roles(*allowed_roles: str) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """FastAPI dependency enforcing backend Role-Based Access Control (RBAC)."""
    allowed_set: Set[str] = set(allowed_roles)

    def _checker(request: Request, user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        if user.get("role") not in allowed_set:
            write_audit_event(
                "AUTHORIZATION_DENIED",
                actor=user.get("sub", "unknown"),
                role=user.get("role", "unknown"),
                outcome="DENIED",
                details={"path": request.url.path, "required_roles": sorted(allowed_set)},
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions for this operation.",
            )
        return user

    return _checker
