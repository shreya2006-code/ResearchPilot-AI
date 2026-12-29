"""Alembic migration environment for ResearchPilot AI.

Reuses the application's existing configuration (`app.core.config.get_settings`)
and SQLAlchemy database URL/metadata builders (`app.core.database.build_database_url`
and `app.core.database.get_metadata`) so credentials are never hardcoded in
`alembic.ini` or exposed in logs or generated migration scripts.
"""

from __future__ import annotations

import sys
from logging.config import fileConfig
from pathlib import Path
from typing import Any, Literal

from alembic import context
from alembic.autogenerate.api import AutogenContext
from pgvector.sqlalchemy import Vector
from sqlalchemy import URL, create_engine, pool

# Ensure `backend/` is importable even when Alembic is invoked from another directory.
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings  # noqa: E402
from app.core.database import build_database_url, get_metadata  # noqa: E402
from app.models.types import UTCDateTime  # noqa: E402

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# Register all SQLAlchemy ORM models (Document, DocumentPage, etc.) onto Base.metadata.
target_metadata = get_metadata()


def render_item(
    type_: str,
    obj: Any,
    autogen_context: AutogenContext,
) -> str | Literal[False]:
    """Render custom application and pgvector SQLAlchemy types cleanly.

    Keeps generated migration scripts self-contained and decoupled from internal
    application type wrappers such as `UTCDateTime`, and ensures `pgvector`
    imports are emitted for `Vector` columns.
    """
    if type_ == "type" and isinstance(obj, UTCDateTime):
        return "sa.DateTime(timezone=True)"
    if type_ == "type" and isinstance(obj, Vector):
        autogen_context.imports.add("import pgvector.sqlalchemy")
        if obj.dim is not None:
            return f"pgvector.sqlalchemy.Vector({obj.dim})"
        return "pgvector.sqlalchemy.Vector()"
    return False


def get_database_url() -> URL:
    """Build the PostgreSQL SQLAlchemy URL from root `.env` / environment settings."""
    return build_database_url(get_settings())


def get_offline_database_url() -> URL:
    """Return a credential-free PostgreSQL URL for offline SQL compilation."""
    return get_database_url().set(username=None, password=None)


def get_configure_options() -> dict[str, Any]:
    """Return shared Alembic EnvironmentContext.configure options.

    Alembic compares indexes, unique constraints, and foreign keys automatically
    using `target_metadata` and its naming convention; `compare_type=True` and
    `compare_server_default=True` enable strict column and default diffing.
    """
    return {
        "target_metadata": target_metadata,
        "compare_type": True,
        "compare_server_default": True,
        "include_schemas": False,
        "render_item": render_item,
    }


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (emit SQL without opening a DB connection)."""
    context.configure(
        url=get_offline_database_url(),
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        **get_configure_options(),
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode using an existing or newly created connection."""
    existing_connection = config.attributes.get("connection")
    if existing_connection is not None:
        context.configure(
            connection=existing_connection,
            **get_configure_options(),
        )
        with context.begin_transaction():
            context.run_migrations()
        return

    settings = get_settings()
    connectable = create_engine(
        build_database_url(settings),
        poolclass=pool.NullPool,
        connect_args={"connect_timeout": settings.db_connect_timeout},
    )

    try:
        with connectable.connect() as connection:
            context.configure(
                connection=connection,
                **get_configure_options(),
            )
            with context.begin_transaction():
                context.run_migrations()
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
