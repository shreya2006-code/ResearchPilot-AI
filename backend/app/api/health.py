"""Health check endpoints for service liveness and database connectivity."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.database import (
    DatabaseConfigurationError,
    DatabaseError,
    check_database_connection,
)

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Response payload for application health checks."""

    status: Literal["ok"]
    service: str
    version: str


class DatabaseHealthResponse(BaseModel):
    """Response payload for PostgreSQL connectivity checks."""

    status: Literal["ok", "error"]
    database: Literal["connected", "unavailable"]
    detail: str | None = None


def get_db_health_checker() -> Callable[[], None]:
    """Dependency provider for database connectivity verification."""
    return check_database_connection


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Application health check",
)
def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return service liveness metadata without requiring a database connection."""
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
    )


@router.get(
    "/health/db",
    response_model=DatabaseHealthResponse,
    response_model_exclude_none=True,
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": DatabaseHealthResponse,
            "description": "Database is misconfigured or unreachable.",
        }
    },
    summary="Database connectivity check",
)
def database_health_check(
    check_db: Callable[[], None] = Depends(get_db_health_checker),
) -> DatabaseHealthResponse | JSONResponse:
    """Test live PostgreSQL connectivity and return a sanitized status payload."""
    try:
        check_db()
    except DatabaseConfigurationError:
        payload = DatabaseHealthResponse(
            status="error",
            database="unavailable",
            detail="Database configuration is incomplete.",
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(exclude_none=True),
        )
    except DatabaseError:
        payload = DatabaseHealthResponse(
            status="error",
            database="unavailable",
            detail="Database connection failed.",
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(exclude_none=True),
        )

    return DatabaseHealthResponse(status="ok", database="connected")
