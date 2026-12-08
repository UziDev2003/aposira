"""Domain errors and the HTTP mapping used by every APOSIRA service.

Business code raises `ServiceError` subclasses. `install_error_handlers`
translates them into a single consistent JSON envelope so a client can
handle failures from commerce, forecasting and vision identically.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("apocore.errors")


class ServiceError(Exception):
    """Base class for expected, client-facing failures."""

    status_code: int = 400
    code: str = "bad_request"

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ValidationError(ServiceError):
    """Input was structurally valid but semantically rejected."""

    status_code = 422
    code = "validation_error"


class NotFoundError(ServiceError):
    """The requested resource does not exist in the requested scope."""

    status_code = 404
    code = "not_found"


class ConflictError(ServiceError):
    """The request conflicts with the current state of the resource."""

    status_code = 409
    code = "conflict"


class AuthenticationError(ServiceError):
    """Credentials were missing or invalid."""

    status_code = 401
    code = "unauthenticated"


class AuthorizationError(ServiceError):
    """The caller is known but not permitted to perform the action."""

    status_code = 403
    code = "forbidden"


class UpstreamError(ServiceError):
    """A downstream dependency (another APOSIRA service) failed."""

    status_code = 502
    code = "upstream_error"


def error_payload(code: str, message: str, details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build the shared error envelope."""
    body: Dict[str, Any] = {"error": {"code": code, "message": message}}
    if details:
        body["error"]["details"] = details
    return body


def install_error_handlers(app: FastAPI) -> None:
    """Register the shared exception handlers on a FastAPI app."""

    @app.exception_handler(ServiceError)
    async def _service_error_handler(request: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=error_payload(exc.code, exc.message, exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=error_payload(
                "validation_error",
                "Request payload failed validation",
                {"errors": _jsonable_errors(exc.errors())},
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = "not_found" if exc.status_code == 404 else "http_error"
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content=error_payload(code, detail),
        )

    @app.exception_handler(Exception)
    async def _unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content=error_payload("internal_error", "An unexpected internal error occurred"),
        )


def _jsonable_errors(errors: Any) -> Any:
    """Strip non-serialisable objects (exceptions) from validation errors."""
    if not isinstance(errors, list):
        return errors
    cleaned = []
    for error in errors:
        if not isinstance(error, dict):
            cleaned.append(str(error))
            continue
        item = {key: value for key, value in error.items() if key != "ctx"}
        ctx = error.get("ctx")
        if isinstance(ctx, dict):
            item["ctx"] = {key: str(value) for key, value in ctx.items()}
        cleaned.append(item)
    return cleaned
