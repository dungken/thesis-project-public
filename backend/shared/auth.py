"""Email-only auth for the MVP.

There are no passwords: the user types an email, we derive a deterministic
`user_id = sha256(email)[:16]` and hand back a signed JWT. The JWT is the only
credential the frontend stores. This is a demo-grade scheme — good enough to
keep one user's CV separate from another's, not a real identity system.
"""
import hashlib
from datetime import datetime, timedelta, timezone

from typing import Optional
import bcrypt
import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from config import settings

# Use bcrypt directly instead of passlib: passlib 1.7.4 is unmaintained and
# breaks against bcrypt >= 4.1/5.x ("password cannot be longer than 72 bytes",
# even for short inputs). bcrypt's own API is stable. We truncate to bcrypt's
# inherent 72-byte limit; existing passlib-made "$2b$" hashes still verify.
def _pw_bytes(password: str) -> bytes:
    return password.encode("utf-8")[:72]

def verify_password(plain_password: str, hashed_password: str) -> bool:
    if not hashed_password:
        return False
    try:
        return bcrypt.checkpw(_pw_bytes(plain_password), hashed_password.encode("utf-8"))
    except (ValueError, TypeError):
        return False

def get_password_hash(password: str) -> str:
    return bcrypt.hashpw(_pw_bytes(password), bcrypt.gensalt()).decode("utf-8")

_bearer = HTTPBearer(auto_error=True)


# The single privileged account. Only this user may use paid LLM providers
# (OpenAI) — see shared.llm_access for how that gate is enforced.
ADMIN_EMAIL = "brave2112love@gmail.com"


def user_id_for_email(email: str) -> str:
    """Deterministic, non-reversible user id derived from the email."""
    normalized = email.strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def is_admin(user: Optional[dict]) -> bool:
    """True if the authenticated user is the admin."""
    return bool(user) and user.get("email") == ADMIN_EMAIL


def is_admin_user_id(user_id: Optional[str]) -> bool:
    """Admin check when only the derived user_id is available (e.g. the chat /
    advisor services and background jobs that receive user_id, not email)."""
    return bool(user_id) and user_id == user_id_for_email(ADMIN_EMAIL)


def create_token(email: str) -> str:
    normalized = email.strip().lower()
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id_for_email(normalized),
        "email": normalized,
        "iat": now,
        "exp": now + timedelta(days=settings.jwt_expire_days),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def verify_token(token: str) -> dict:
    try:
        return jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")


def get_current_user(
    creds: HTTPAuthorizationCredentials = Depends(_bearer),
) -> dict:
    """FastAPI dependency → returns {user_id, email} for the bearer token."""
    payload = verify_token(creds.credentials)
    return {"user_id": payload["sub"], "email": payload.get("email")}

def require_admin(user: dict = Depends(get_current_user)) -> dict:
    """Dependency that requires the user to be the hardcoded admin."""
    if not is_admin(user):
        raise HTTPException(status_code=403, detail="Forbidden: Admins only")
    return user

_bearer_opt = HTTPBearer(auto_error=False)

def get_current_user_optional(
    creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_opt),
) -> Optional[dict]:
    """Optional user context for public endpoints."""
    if not creds:
        return None
    try:
        payload = verify_token(creds.credentials)
        return {"user_id": payload["sub"], "email": payload.get("email")}
    except Exception:
        return None

