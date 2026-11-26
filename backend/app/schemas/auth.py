from __future__ import annotations

from typing import Any

from pydantic import BaseModel, EmailStr, Field, field_validator

from app.schemas.common import ORM


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=72)
    full_name: str = Field("", max_length=200)

    @field_validator("password")
    @classmethod
    def _strength(cls, v: str) -> str:
        if v.isdigit() or v.isalpha() or (v.lower() == v and not any(c.isdigit() for c in v)):
            raise ValueError("password must mix letters with digits or symbols")
        return v


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(max_length=72)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(max_length=2048)


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"  # noqa: S105 - OAuth2 token type
    expires_in: int


class UserOut(ORM):
    id: int
    email: str
    full_name: str
    settings: dict[str, Any]


class SettingsUpdate(BaseModel):
    full_name: str | None = Field(None, max_length=200)
    theme: str | None = Field(None, pattern="^(light|dark|system)$")
    default_alpha: float | None = Field(None, gt=0, lt=1)
    default_correction: str | None = Field(None, pattern="^(none|bonferroni|benjamini_hochberg)$")


class PasswordChange(BaseModel):
    current_password: str = Field(max_length=72)
    new_password: str = Field(min_length=10, max_length=72)
