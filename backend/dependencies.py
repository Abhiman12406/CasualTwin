"""Shared FastAPI dependencies and exception mapping helpers."""

from __future__ import annotations

import logging

from fastapi import HTTPException, status
from starlette.requests import HTTPConnection

from backend.service import (
    CausalTwinService,
    GraphNotFoundError,
    InvalidRequestError,
    RunNotFoundError,
)

logger = logging.getLogger(__name__)


def get_service(conn: HTTPConnection) -> CausalTwinService:
    """Resolve the active ``CausalTwinService`` from application state."""
    return conn.app.state.service


def raise_http_for_service_error(exc: Exception) -> HTTPException:
    """Convert domain service exceptions into consistent HTTP status codes."""
    if isinstance(exc, RunNotFoundError | GraphNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, InvalidRequestError):
        return HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    logger.exception("Unhandled service error", exc_info=exc)
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Internal server error.",
    )
