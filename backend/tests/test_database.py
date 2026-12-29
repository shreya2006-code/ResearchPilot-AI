"""Unit tests for configuration and SQLAlchemy database utilities."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from pydantic import SecretStr
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

from app.core.config import PROJECT_ROOT, ROOT_ENV_FILE, Settings
from app.core.database import (
    DatabaseConfigurationError,
    DatabaseConnectionError,
    build_database_url,
    check_database_connection,
    create_database_engine,
    dispose_engine,
    get_db,
    get_engine,
    get_session_factory,
)


def test_root_env_file_points_to_repository_root() -> None:
    assert ROOT_ENV_FILE == PROJECT_ROOT / ".env"
    assert (PROJECT_ROOT / "backend").is_dir()


def test_settings_has_no_hardcoded_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD"):
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None)

    assert settings.db_host is None
    assert settings.db_name is None
    assert settings.db_user is None
    assert settings.db_password is None
    assert settings.missing_database_settings() == [
        "DB_HOST",
        "DB_NAME",
        "DB_USER",
        "DB_PASSWORD",
    ]


def test_settings_masks_password_in_repr() -> None:
    secret_value = "p@ss:w/rd?#% 123"
    settings = Settings(
        _env_file=None,
        db_host="127.0.0.1",
        db_port=5432,
        db_name="researchpilot",
        db_user="researchpilot_app",
        db_password=SecretStr(secret_value),
    )

    assert secret_value not in repr(settings)
    assert secret_value not in str(settings)


def test_build_database_url_uses_psycopg_and_preserves_special_characters() -> None:
    special_password = "p@ss:w/rd?#%&=+ 123!"
    settings = Settings(
        _env_file=None,
        db_host="127.0.0.1",
        db_port=5432,
        db_name="researchpilot",
        db_user="researchpilot_app",
        db_password=SecretStr(special_password),
    )

    url = build_database_url(settings)

    assert url.drivername == "postgresql+psycopg"
    assert url.host == "127.0.0.1"
    assert url.port == 5432
    assert url.database == "researchpilot"
    assert url.username == "researchpilot_app"
    assert url.password == special_password
    assert special_password not in repr(url)


def test_build_database_url_raises_when_required_settings_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in ("DB_HOST", "DB_NAME", "DB_USER", "DB_PASSWORD"):
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None, db_host="127.0.0.1", db_name="researchpilot")

    with pytest.raises(DatabaseConfigurationError) as exc_info:
        build_database_url(settings)

    assert "DB_USER" in str(exc_info.value)
    assert "DB_PASSWORD" in str(exc_info.value)


def test_create_database_engine_applies_pooling_configuration() -> None:
    settings = Settings(
        _env_file=None,
        db_host="127.0.0.1",
        db_port=5432,
        db_name="researchpilot",
        db_user="researchpilot_app",
        db_password=SecretStr("p@ssword#1"),
        db_pool_size=7,
        db_max_overflow=12,
        db_pool_timeout=20,
        db_pool_recycle=900,
    )

    engine = create_database_engine(settings)
    try:
        assert engine.url.drivername == "postgresql+psycopg"
        assert engine.pool._pre_ping is True  # type: ignore[attr-defined]
        assert engine.pool.size() == 7  # type: ignore[attr-defined]
        assert engine.pool._max_overflow == 12  # type: ignore[attr-defined]
        assert engine.pool._timeout == 20  # type: ignore[attr-defined]
        assert engine.pool._recycle == 900  # type: ignore[attr-defined]
    finally:
        engine.dispose()


def test_check_database_connection_executes_select_one() -> None:
    sqlite_engine = create_engine("sqlite:///:memory:")
    try:
        check_database_connection(engine=sqlite_engine)
    finally:
        sqlite_engine.dispose()


def test_check_database_connection_hides_sensitive_driver_errors() -> None:
    fake_secret = "super_secret_p@ssword!"
    mock_engine = MagicMock()
    mock_engine.connect.side_effect = OperationalError(
        "SELECT 1",
        {},
        Exception(f"password authentication failed: {fake_secret}"),
    )

    with pytest.raises(DatabaseConnectionError) as exc_info:
        check_database_connection(engine=mock_engine)

    assert fake_secret not in str(exc_info.value)
    assert "Unable to connect to the database." == str(exc_info.value)


def test_get_db_yields_and_closes_session(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_session = MagicMock()
    mock_factory = MagicMock(return_value=mock_session)
    monkeypatch.setattr("app.core.database.get_session_factory", lambda: mock_factory)

    generator = get_db()
    yielded = next(generator)
    assert yielded is mock_session
    mock_session.close.assert_not_called()

    with pytest.raises(StopIteration):
        next(generator)
    mock_session.close.assert_called_once()


def test_dispose_engine_is_safe_when_uninitialized() -> None:
    get_session_factory.cache_clear()
    get_engine.cache_clear()

    dispose_engine()

    assert get_engine.cache_info().currsize == 0
    assert get_session_factory.cache_info().currsize == 0
