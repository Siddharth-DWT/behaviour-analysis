# backend/core/auth.py
"""
NEXUS Backend - Authentication Module
Password hashing (bcrypt), JWT tokens, and FastAPI auth dependencies.
"""
import os
import re
import time
import uuid as _uuid
import secrets
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import Request, HTTPException, Depends
from jose import jwt, JWTError, ExpiredSignatureError
import bcrypt

logger = logging.getLogger("nexus.gateway.auth")


def generate_verification_token() -> str:
    return secrets.token_urlsafe(48)


# ── JWT Configuration ──

JWT_SECRET = os.getenv("JWT_SECRET", "")
if not JWT_SECRET:
    JWT_SECRET = secrets.token_hex(32)
    logger.warning(
        "JWT_SECRET not set — using auto-generated secret (will change on restart!)"
    )
else:
    logger.info("Using JWT_SECRET from environment")

JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "30"))
REFRESH_TOKEN_EXPIRE_DAYS = int(os.getenv("JWT_REFRESH_TOKEN_EXPIRE_DAYS", "30"))

# ── Password hashing (bcrypt directly — passlib is incompatible with bcrypt>=4.1) ──


def hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))


# ── Email / Password validation ──

EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")
PASSWORD_RE_UPPER = re.compile(r"[A-Z]")
PASSWORD_RE_DIGIT = re.compile(r"\d")


def validate_email(email: str) -> str:
    email = email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(422, "Invalid email format")
    return email


def validate_password(password: str) -> None:
    if len(password) < 8:
        raise HTTPException(422, "Password must be at least 8 characters")
    if not PASSWORD_RE_UPPER.search(password):
        raise HTTPException(422, "Password must contain at least 1 uppercase letter")
    if not PASSWORD_RE_DIGIT.search(password):
        raise HTTPException(422, "Password must contain at least 1 number")


# ── JWT Token creation ──


def create_access_token(user_id: str, email: str, role: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "email": email,
        "role": role,
        "iat": now,
        "exp": now + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
        "type": "access",
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def create_refresh_token_value() -> tuple[str, datetime]:
    """Generate a secure random refresh token string and its expiry."""
    token = secrets.token_urlsafe(64)
    expires_at = datetime.now(timezone.utc) + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)
    return token, expires_at


def verify_access_token(token: str) -> dict:
    """Verify and decode an access JWT. Returns payload dict or raises 401."""
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except ExpiredSignatureError:
        raise HTTPException(401, "Token has expired")
    except JWTError:
        raise HTTPException(401, "Invalid token")

    # Explicit expiry check as a defence-in-depth measure: python-jose catches
    # ExpiredSignatureError above, but this guards against clock skew edge cases
    # or tokens that were decoded without exp validation by a misconfigured call.
    if payload.get("exp", 0) < time.time():
        raise HTTPException(401, "Token has expired")

    if payload.get("type") != "access":
        raise HTTPException(401, "Invalid token type")

    return payload


# ── FastAPI Dependencies ──


async def get_current_user(request: Request) -> dict:
    """
    Extract and verify the Bearer token from the Authorization header.
    Returns a dict with {id, email, role, full_name} or raises 401.
    """
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(401, "Missing or invalid Authorization header")

    token = auth_header[7:]

    # ── API-key branch: 'Bearer nxs_…' resolves via the API-key resolver and
    # returns the SAME user dict shape, so require_role() / all routes work as-is. ──
    if token.startswith("nxs_"):
        from core.api_keys import resolve_api_key, DEFAULT_RATE_LIMIT
        from core.rate_limit import enforce_rate_limit

        api_user = await resolve_api_key(token)
        if api_user is None:
            raise HTTPException(401, "Invalid or revoked API key")
        await enforce_rate_limit(
            request,
            api_user["_api_key_id"],
            api_user.get("_rate_limit_per_min", DEFAULT_RATE_LIMIT),
        )
        return api_user

    # ── The NEXUS MCP server, acting for someone who signed in through Auth0 ──
    if token.startswith(MCP_SERVICE_PREFIX):
        return await _user_for_mcp_server(request, token)

    return await user_from_access_token(token)


# Shared secret between this backend and the hosted MCP server (mcp_server/).
# Unset = the MCP server can't sign in. It vouches for an email address, so treat
# it like a master key: long, random, and only in the two servers' environments.
MCP_SERVICE_PREFIX = "nxm_"
MCP_SERVICE_TOKEN = os.getenv("MCP_SERVICE_TOKEN", "").strip()
MCP_USER_HEADER = "X-Nexus-User-Email"
_MCP_MIN_LENGTH = 40
_MCP_RATE_LIMIT_PER_MIN = 120


async def _user_for_mcp_server(request: Request, token: str) -> dict:
    """
    The NEXUS account of the person the MCP server vouches for, created on their
    first sign-in when MCP_AUTO_CREATE_ACCOUNTS allows it. Never more than
    the member role: an admin sees only their own recordings through Claude, so
    this token can't be used to read the whole organisation at once.
    """
    if (
        len(MCP_SERVICE_TOKEN) < _MCP_MIN_LENGTH
        or not MCP_SERVICE_TOKEN.startswith(MCP_SERVICE_PREFIX)
        or not secrets.compare_digest(token.encode(), MCP_SERVICE_TOKEN.encode())
    ):
        raise HTTPException(401, "Invalid MCP service token")

    email = request.headers.get(MCP_USER_HEADER, "").strip().lower()
    if not email:
        raise HTTPException(401, "No user given")
    if not EMAIL_RE.match(email):
        raise HTTPException(401, "Invalid email address")

    from core.account_provisioning import create_account
    from core.database import get_pool
    from core.rate_limit import enforce_rate_limit

    pool = await get_pool()
    find = """
        SELECT id, email, full_name, role, org_id
        FROM users WHERE lower(email) = $1 AND is_active AND is_verified
    """
    row = await pool.fetchrow(find, email)
    if not row:
        # Claude makes several requests at once, so another one may be creating
        # the same account: look again whoever won.
        await create_account(pool, email)
        row = await pool.fetchrow(find, email)
    if not row:
        raise HTTPException(403, f"No active NEXUS account for {email}. Sign up in the NEXUS dashboard first.")
    await enforce_rate_limit(request, f"mcp:{row['id']}", _MCP_RATE_LIMIT_PER_MIN)
    return {
        "id": str(row["id"]),
        "email": row["email"],
        "full_name": row["full_name"],
        "role": "viewer" if row["role"] == "viewer" else "member",
        "org_id": str(row["org_id"]) if row["org_id"] else None,
        "_via_mcp": True,
    }


async def user_from_access_token(token: str) -> dict:
    """
    Resolve an access JWT to the active user's dict (same shape as
    get_current_user). Used directly by media routes that take ?token=.
    """
    return await active_user(verify_access_token(token)["sub"])


async def active_user(user_id: str) -> dict:
    """The user with this id as get_current_user returns them; 401/403 when gone or deactivated."""
    from core.database import get_pool  # updated import for monolith

    pool = await get_pool()
    row = await pool.fetchrow(
        """
        SELECT id, email, full_name, role, company, avatar_url, org_id,
               is_active, created_at, last_login_at
        FROM users WHERE id = $1
        """,
        _uuid.UUID(user_id),
    )
    if not row:
        raise HTTPException(401, "User not found")
    if not row["is_active"]:
        raise HTTPException(403, "Account is deactivated")

    return {
        "id": str(row["id"]),
        "email": row["email"],
        "full_name": row["full_name"],
        "role": row["role"],
        "company": row["company"],
        "avatar_url": row["avatar_url"],
        "org_id": str(row["org_id"]) if row["org_id"] else None,
        "created_at": row["created_at"].isoformat() if row["created_at"] else None,
        "last_login_at": row["last_login_at"].isoformat() if row["last_login_at"] else None,
    }


# Role hierarchy: admin > member > viewer
ROLE_HIERARCHY = {"viewer": 0, "member": 1, "admin": 2}


def require_role(required_role: str):
    """
    Returns a FastAPI dependency that checks the user has at least the required role.
    Usage: current_user: dict = Depends(require_role("member"))
    """
    async def _dependency(request: Request) -> dict:
        user = await get_current_user(request)
        user_level = ROLE_HIERARCHY.get(user["role"], 0)
        required_level = ROLE_HIERARCHY.get(required_role, 0)
        if user_level < required_level:
            raise HTTPException(403, f"Requires {required_role} role or higher")
        return user

    return _dependency


def require_interactive_user(required_role: str = "member"):
    """
    Like require_role, but rejects API-key callers. For routes a key must not
    reach (managing keys, reading the callback signing secret): a leaked key
    must not be able to mint more keys or learn the secret.
    """
    role_check = require_role(required_role)

    async def _dependency(request: Request) -> dict:
        user = await role_check(request)
        if user.get("_api_key_id") or user.get("_via_mcp"):
            raise HTTPException(403, "This endpoint requires an interactive login, not an API key")
        return user

    return _dependency


# ── Session access (owner + admins) ──


def can_access_session(session: dict, user: dict) -> bool:
    """Owners see their own sessions; admins see every session in their org."""
    if user.get("role") == "admin":
        return True
    owner = session.get("user_id")
    return owner is not None and str(owner) == str(user.get("id"))


async def get_accessible_session(session_id: str, user: dict) -> dict:
    """
    Fetch a session the caller may access, or raise 404.
    404 (not 403) for both "missing" and "not yours" so ids can't be probed.
    """
    try:
        _uuid.UUID(session_id)
    except (ValueError, TypeError):
        raise HTTPException(404, "Session not found")

    from core.database import get_session, DEV_ORG_ID

    session = await get_session(session_id, user.get("org_id") or DEV_ORG_ID)
    if not session or not can_access_session(session, user):
        raise HTTPException(404, "Session not found")
    return session


# ── DB helpers for auth tokens ──


async def store_refresh_token(
    user_id: str,
    refresh_token: str,
    expires_at: datetime,
    device_info: Optional[str] = None,
) -> None:
    from core.database import get_pool  # updated import for monolith

    pool = await get_pool()
    await pool.execute(
        """
        INSERT INTO auth_tokens (user_id, refresh_token, device_info, expires_at)
        VALUES ($1, $2, $3, $4)
        """,
        _uuid.UUID(user_id),
        refresh_token,
        device_info,
        expires_at,
    )


async def verify_and_consume_refresh_token(refresh_token: str) -> Optional[dict]:
    """
    Look up a refresh token, verify it hasn't expired, delete it (single-use),
    and return the associated user.
    """
    from core.database import get_pool  # updated import for monolith

    pool = await get_pool()

    row = await pool.fetchrow(
        """
        DELETE FROM auth_tokens
        WHERE refresh_token = $1 AND expires_at > NOW()
        RETURNING user_id
        """,
        refresh_token,
    )
    if not row:
        return None

    user_id = row["user_id"]
    user = await pool.fetchrow(
        """
        SELECT id, email, full_name, role, company, avatar_url, org_id,
               is_active, created_at, last_login_at
        FROM users WHERE id = $1 AND is_active = true
        """,
        user_id,
    )
    if not user:
        return None

    return {
        "id": str(user["id"]),
        "email": user["email"],
        "full_name": user["full_name"],
        "role": user["role"],
        "company": user["company"],
        "avatar_url": user["avatar_url"],
        "org_id": str(user["org_id"]) if user["org_id"] else None,
        "created_at": user["created_at"].isoformat() if user["created_at"] else None,
        "last_login_at": user["last_login_at"].isoformat() if user["last_login_at"] else None,
    }


async def delete_refresh_token(refresh_token: str) -> None:
    from core.database import get_pool  # updated import for monolith

    pool = await get_pool()
    await pool.execute(
        "DELETE FROM auth_tokens WHERE refresh_token = $1",
        refresh_token,
    )


async def cleanup_expired_tokens() -> int:
    """Delete expired refresh tokens. Returns count deleted."""
    from core.database import get_pool  # updated import for monolith

    pool = await get_pool()
    result = await pool.execute(
        "DELETE FROM auth_tokens WHERE expires_at < NOW()"
    )
    try:
        return int(result.split()[-1])
    except (ValueError, IndexError):
        return 0
