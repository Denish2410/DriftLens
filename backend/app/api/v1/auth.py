from __future__ import annotations

from fastapi import APIRouter, status
from sqlalchemy import select

from app.api.deps import DB, CurrentUser
from app.core.config import get_settings
from app.core.errors import AuthError, ConflictError
from app.core.security import create_token, decode_token, hash_password, verify_password
from app.models import User
from app.schemas.auth import (
    LoginRequest,
    PasswordChange,
    RefreshRequest,
    RegisterRequest,
    SettingsUpdate,
    TokenPair,
    UserOut,
)
from app.services import audit

router = APIRouter(prefix="/auth", tags=["auth"])

# Constant-time-ish failure path: verify against a dummy hash when the user is unknown.
_DUMMY_HASH = hash_password("dummy-password-for-timing-1")


def _tokens(user: User) -> TokenPair:
    access, _ = create_token(user.id, "access", user.token_version)
    refresh, _ = create_token(user.id, "refresh", user.token_version)
    return TokenPair(
        access_token=access,
        refresh_token=refresh,
        expires_in=get_settings().access_token_minutes * 60,
    )


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def register(body: RegisterRequest, db: DB) -> User:
    email = body.email.lower()
    if db.scalar(select(User.id).where(User.email == email)):
        raise ConflictError("An account with this email already exists")
    user = User(
        email=email,
        password_hash=hash_password(body.password),
        full_name=body.full_name,
        settings={"theme": "system"},
    )
    db.add(user)
    db.flush()
    audit.record(db, "user.register", "user", user.id, user_id=user.id)
    return user


@router.post("/login", response_model=TokenPair)
def login(body: LoginRequest, db: DB) -> TokenPair:
    user = db.scalar(select(User).where(User.email == body.email.lower()))
    valid = verify_password(body.password, user.password_hash if user else _DUMMY_HASH)
    if user is None or not valid or not user.is_active:
        raise AuthError("Incorrect email or password")
    audit.record(db, "user.login", "user", user.id, user_id=user.id)
    return _tokens(user)


@router.post("/refresh", response_model=TokenPair)
def refresh(body: RefreshRequest, db: DB) -> TokenPair:
    payload = decode_token(body.refresh_token, "refresh")
    user = db.get(User, int(payload["sub"]))
    if user is None or not user.is_active or user.token_version != payload.get("ver"):
        raise AuthError("Refresh token revoked")
    return _tokens(user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(user: CurrentUser, db: DB) -> None:
    """Revoke every outstanding access and refresh token for this user."""
    user.token_version += 1
    audit.record(db, "user.logout", "user", user.id, user_id=user.id)


@router.get("/me", response_model=UserOut)
def me(user: CurrentUser) -> User:
    return user


@router.patch("/me/settings", response_model=UserOut)
def update_settings(body: SettingsUpdate, user: CurrentUser, db: DB) -> User:
    data = body.model_dump(exclude_none=True)
    if "full_name" in data:
        user.full_name = data.pop("full_name")
    user.settings = {**user.settings, **data}
    return user


@router.post("/me/password", status_code=status.HTTP_204_NO_CONTENT)
def change_password(body: PasswordChange, user: CurrentUser, db: DB) -> None:
    if not verify_password(body.current_password, user.password_hash):
        raise AuthError("Current password is incorrect")
    RegisterRequest(email=user.email, password=body.new_password)  # reuse strength rules
    user.password_hash = hash_password(body.new_password)
    user.token_version += 1
    audit.record(db, "user.password_change", "user", user.id, user_id=user.id)
