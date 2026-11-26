"""Consistent error responses. Internal details and stack traces never reach clients."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import get_logger


class AppError(Exception):
    status_code = status.HTTP_400_BAD_REQUEST
    code = "bad_request"

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class NotFoundError(AppError):
    status_code, code = status.HTTP_404_NOT_FOUND, "not_found"


class ConflictError(AppError):
    status_code, code = status.HTTP_409_CONFLICT, "conflict"


class AuthError(AppError):
    status_code, code = status.HTTP_401_UNAUTHORIZED, "unauthorized"


class ForbiddenError(AppError):
    status_code, code = status.HTTP_403_FORBIDDEN, "forbidden"


class ValidationFailed(AppError):
    status_code, code = 422, "validation_error"


class PayloadTooLarge(AppError):
    status_code, code = 413, "payload_too_large"


class RateLimited(AppError):
    status_code, code = status.HTTP_429_TOO_MANY_REQUESTS, "rate_limited"


def _body(code: str, message: str, details: Any = None) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "details": details or {}}}


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError) -> JSONResponse:
        headers = {"WWW-Authenticate": "Bearer"} if isinstance(exc, AuthError) else None
        return JSONResponse(
            _body(exc.code, exc.message, exc.details), exc.status_code, headers=headers
        )

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")}
            for e in exc.errors()
        ]
        return JSONResponse(
            _body("validation_error", "Request validation failed", {"errors": errors}), 422
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(_body("http_error", str(exc.detail)), exc.status_code)

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        get_logger("errors").error(
            "unhandled_exception", error_type=type(exc).__name__, exc_info=exc
        )
        return JSONResponse(_body("internal_error", "An internal error occurred."), 500)
