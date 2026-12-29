"""
FastAPI dependency injection utilities.
"""

from fastapi import Depends, Header, HTTPException, status
from typing import Optional, List
from sqlalchemy.orm import Session
from cctv_forensics.database.session import get_db
from cctv_forensics.m2_integrity.storage import StorageBackend, create_storage_backend
from cctv_forensics.m3_engine.execution import ExecutionEngine
from cctv_forensics.api.auth import AuthenticatedUser, verify_access_token


def get_worm_storage() -> StorageBackend:
    """Return the explicitly selected evidence backend (local by default)."""
    return create_storage_backend()


def get_execution_engine(db: Session = Depends(get_db)) -> ExecutionEngine:
    return ExecutionEngine(db)


def get_current_user(authorization: Optional[str] = Header(None)) -> AuthenticatedUser:
    """Extract and verify JWT from Authorization header."""
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header: Bearer token required"
        )
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format: expected 'Bearer <token>'"
        )
    return verify_access_token(parts[1])


def require_roles(*allowed_roles: str):
    """Enforce that authenticated user possesses at least one required role."""
    def role_checker(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
        if not any(role in user.roles for role in allowed_roles):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access Denied: User '{user.user_id}' with roles {user.roles} is not authorized. Required: {list(allowed_roles)}"
            )
        return user
    return role_checker


