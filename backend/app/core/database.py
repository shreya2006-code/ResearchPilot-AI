"""SQLAlchemy 2.x database engine, session factory, and connectivity helpers."""

from __future__ import annotations

import logging
from collections.abc import Generator
from functools import lru_cache

from sqlalchemy import Engine, MetaData, URL, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_N_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class DatabaseError(Exception):
    """Base exception for safe, non-sensitive database errors."""


class DatabaseConfigurationError(DatabaseError):
    """Raised when required database configuration is missing or invalid."""


class DatabaseConnectionError(DatabaseError):
    """Raised when establishing or verifying a database connection fails."""


class Base(DeclarativeBase):
    """Base class for SQLAlchemy ORM models."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def get_metadata() -> MetaData:
    """Ensure all ORM models are imported and return the populated SQLAlchemy MetaData."""
    import app.models  # noqa: F401

    return Base.metadata


def build_database_url(settings: Settings) -> URL:
    """Construct a PostgreSQL SQLAlchemy URL using the psycopg 3 driver.

    Uses ``URL.create()`` so special characters in credentials (such as ``@``, ``:``,
    ``/``, ``?``, or ``%``) are passed safely without URL string parsing issues.
    """
    missing = settings.missing_database_settings()
    if missing:
        raise DatabaseConfigurationError(
            f"Missing required database settings: {', '.join(missing)}."
        )

    assert settings.db_host is not None
    assert settings.db_name is not None
    assert settings.db_user is not None
    assert settings.db_password is not None

    return URL.create(
        drivername="postgresql+psycopg",
        username=settings.db_user.strip(),
        password=settings.db_password.get_secret_value(),
        host=settings.db_host.strip(),
        port=settings.db_port,
        database=settings.db_name.strip(),
    )


def create_database_engine(settings: Settings) -> Engine:
    """Create a configured SQLAlchemy Engine with sensible connection pooling."""
    database_url = build_database_url(settings)
    return create_engine(
        database_url,
        pool_pre_ping=True,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout,
        pool_recycle=settings.db_pool_recycle,
        echo=settings.db_echo,
        connect_args={"connect_timeout": settings.db_connect_timeout},
    )


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Return the shared application SQLAlchemy Engine."""
    return create_database_engine(get_settings())


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    """Return the shared SQLAlchemy session factory."""
    return sessionmaker(
        bind=get_engine(),
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency that yields a database session and closes it afterwards."""
    session_factory = get_session_factory()
    session = session_factory()
    try:
        yield session
    finally:
        session.close()


def check_database_connection(engine: Engine | None = None) -> None:
    """Verify PostgreSQL connectivity by executing a lightweight ``SELECT 1`` query.

    Raises ``DatabaseConfigurationError`` if configuration is incomplete or
    ``DatabaseConnectionError`` if the database cannot be reached. Sensitive
    connection details are never included in raised exceptions.
    """
    try:
        target_engine = engine if engine is not None else get_engine()
        with target_engine.connect() as connection:
            result = connection.execute(text("SELECT 1")).scalar_one()
        if result != 1:
            raise DatabaseConnectionError("Unexpected database health check result.")
    except DatabaseConfigurationError:
        raise
    except DatabaseConnectionError:
        raise
    except SQLAlchemyError as exc:
        logger.warning(
            "Database connectivity check failed (%s).",
            type(exc).__name__,
        )
        raise DatabaseConnectionError("Unable to connect to the database.") from exc


def dispose_engine() -> None:
    """Dispose the shared engine (if initialized) and clear cached factories."""
    if get_engine.cache_info().currsize > 0:
        get_engine().dispose()
    get_session_factory.cache_clear()
    get_engine.cache_clear()
