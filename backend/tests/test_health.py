"""Tests for application and database health endpoints (no live database required)."""

from __future__ import annotations

from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from app.api.health import get_db_health_checker
from app.core.config import Settings, get_settings
from app.core.database import DatabaseConfigurationError, DatabaseConnectionError
from app.main import create_app


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """Create a fresh FastAPI TestClient isolated from local `.env` values."""
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None)
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_endpoint_returns_ok_without_database(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "ResearchPilot AI",
        "version": "0.1.0",
    }


def test_health_db_endpoint_returns_connected_when_check_succeeds(
    client: TestClient,
) -> None:
    def healthy_check() -> None:
        return None

    client.app.dependency_overrides[get_db_health_checker] = lambda: healthy_check

    response = client.get("/health/db")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "database": "connected",
    }


def test_health_db_endpoint_returns_503_safely_on_connection_error(
    client: TestClient,
) -> None:
    def failing_check() -> None:
        raise DatabaseConnectionError("Unable to connect to the database.")

    client.app.dependency_overrides[get_db_health_checker] = lambda: failing_check

    response = client.get("/health/db")

    assert response.status_code == 503
    assert response.json() == {
        "status": "error",
        "database": "unavailable",
        "detail": "Database connection failed.",
    }


def test_health_db_endpoint_returns_503_safely_on_configuration_error(
    client: TestClient,
) -> None:
    def misconfigured_check() -> None:
        raise DatabaseConfigurationError(
            "Missing required database settings: DB_PASSWORD."
        )

    client.app.dependency_overrides[get_db_health_checker] = lambda: misconfigured_check

    response = client.get("/health/db")

    assert response.status_code == 503
    body = response.json()
    assert body == {
        "status": "error",
        "database": "unavailable",
        "detail": "Database configuration is incomplete.",
    }
    assert "DB_PASSWORD" not in response.text
