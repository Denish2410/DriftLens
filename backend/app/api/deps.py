"""Request dependencies: database session, authenticated user and project ownership."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, Header, Path
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.errors import AuthError, NotFoundError
from app.core.security import decode_token, hash_api_key
from app.models import ApiKey, Project, User

bearer = HTTPBearer(auto_error=False)
DB = Annotated[Session, Depends(get_db)]


def current_user(db: DB, creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> User:
    if creds is None or creds.scheme.lower() != "bearer":
        raise AuthError("Not authenticated")
    payload = decode_token(creds.credentials, "access")
    user = db.get(User, int(payload["sub"]))
    if user is None or not user.is_active or user.token_version != payload.get("ver"):
        raise AuthError("Invalid or revoked token")
    return user


CurrentUser = Annotated[User, Depends(current_user)]


def owned_project(project_id: Annotated[int, Path(ge=1)], user: CurrentUser, db: DB) -> Project:
    """Return the project only if the caller owns it. Others get 404 (no existence leak)."""
    project = db.get(Project, project_id)
    if project is None or project.owner_id != user.id:
        raise NotFoundError("Project not found")
    return project


OwnedProject = Annotated[Project, Depends(owned_project)]


def ingestion_project(db: DB, x_api_key: Annotated[str | None, Header()] = None) -> Project:
    if not x_api_key:
        raise AuthError("Missing X-API-Key header")
    key = db.scalar(select(ApiKey).where(ApiKey.key_hash == hash_api_key(x_api_key)))
    if key is None or key.revoked_at is not None:
        raise AuthError("Invalid API key")
    key.last_used_at = datetime.now(UTC)
    project = db.get(Project, key.project_id)
    if project is None:
        raise AuthError("Invalid API key")
    return project


IngestionProject = Annotated[Project, Depends(ingestion_project)]
