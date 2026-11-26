"""Validated application settings loaded from environment variables (prefix DRIFTLENS_)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

INSECURE_DEFAULT = "change-me-to-a-long-random-value-of-at-least-32-chars"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DRIFTLENS_", env_file=".env", extra="ignore")

    app_name: str = "DriftLens"
    environment: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    api_prefix: str = "/api/v1"
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])

    secret_key: str = Field(min_length=32)
    access_token_minutes: int = Field(30, ge=1, le=24 * 60)
    refresh_token_days: int = Field(7, ge=1, le=90)

    database_url: str = "postgresql+psycopg://driftlens:driftlens@localhost:5432/driftlens"
    redis_url: str = "redis://localhost:6379/0"
    job_backend: Literal["thread", "rq"] = "thread"
    job_timeout_seconds: int = Field(900, ge=10, le=24 * 3600)
    max_concurrent_jobs_per_user: int = Field(3, ge=1, le=50)

    storage_dir: Path = Path("./storage")
    max_upload_mb: int = Field(50, ge=1, le=1024)
    max_dataset_rows: int = Field(1_000_000, ge=100)
    max_dataset_columns: int = Field(500, ge=1)

    ingest_rate_limit_per_minute: int = Field(600, ge=1)
    mlflow_tracking_uri: str | None = None

    @field_validator("secret_key")
    @classmethod
    def _reject_placeholder(cls, v: str) -> str:
        if v == INSECURE_DEFAULT:
            raise ValueError("DRIFTLENS_SECRET_KEY still has the placeholder value; set a real one")
        return v

    @field_validator("mlflow_tracking_uri")
    @classmethod
    def _empty_to_none(cls, v: str | None) -> str | None:
        return v or None

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
