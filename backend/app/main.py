"""FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import (
    analyses,
    auth,
    datasets,
    estimation,
    experiments,
    health,
    incidents,
    ingestion,
    models,
    projects,
    reports,
)
from app.core.config import get_settings
from app.core.database import get_session_factory
from app.core.errors import install_error_handlers
from app.core.logging import RequestContextMiddleware, configure_logging, get_logger


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    from app.workers.runner import recover_interrupted

    try:
        with get_session_factory()() as db:
            recovered = recover_interrupted(db)
            db.commit()
        if recovered:
            get_logger("startup").warning("recovered_interrupted_experiments", count=recovered)
    except Exception as exc:  # database may not be migrated yet; readiness reports it
        get_logger("startup").warning("recovery_skipped", error=type(exc).__name__)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    app = FastAPI(
        title=f"{settings.app_name} API",
        version="0.1.0",
        lifespan=lifespan,
        description="AI/ML reliability platform: drift detection, stress testing, "
        "vulnerability analysis and model monitoring.",
        docs_url=f"{settings.api_prefix}/docs",
        openapi_url=f"{settings.api_prefix}/openapi.json",
    )
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-ID"],
    )
    install_error_handlers(app)
    prefix = settings.api_prefix
    app.include_router(health.router, prefix=prefix)
    for module in (
        auth,
        projects,
        models,
        datasets,
        analyses,
        estimation,
        experiments,
        incidents,
        reports,
    ):
        app.include_router(module.router, prefix=prefix)
    app.include_router(analyses.catalog, prefix=prefix)
    app.include_router(ingestion.ingest, prefix=prefix)
    app.include_router(ingestion.router, prefix=prefix)
    return app


app = create_app()
