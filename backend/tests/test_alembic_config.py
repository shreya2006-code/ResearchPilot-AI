"""Tests for Alembic migration configuration and environment wiring (no live DB)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import alembic
import pytest
from alembic.autogenerate import produce_migrations
from alembic.autogenerate.api import AutogenContext
from alembic.autogenerate.render import _render_cmd_body
from alembic.config import Config
from alembic.runtime.environment import EnvironmentContext
from alembic.script import ScriptDirectory
from packaging.requirements import Requirement
from pgvector.sqlalchemy import Vector
from pydantic import SecretStr
from sqlalchemy import create_engine

from app.core.config import Settings
from app.core.database import NAMING_CONVENTION
from app.models.types import UTCDateTime

BACKEND_DIR = Path(__file__).resolve().parents[1]
ALEMBIC_INI_PATH = BACKEND_DIR / "alembic.ini"
ALEMBIC_DIR = BACKEND_DIR / "alembic"
REQUIREMENTS_PATH = BACKEND_DIR / "requirements.txt"


def test_alembic_structure_and_ini_contain_no_hardcoded_credentials() -> None:
    assert ALEMBIC_INI_PATH.is_file()
    assert (ALEMBIC_DIR / "env.py").is_file()
    assert (ALEMBIC_DIR / "script.py.mako").is_file()
    assert (ALEMBIC_DIR / "versions").is_dir()

    raw_ini = ALEMBIC_INI_PATH.read_text(encoding="utf-8")
    assert "DB_PASSWORD" not in raw_ini
    assert "postgresql://" not in raw_ini
    assert "postgresql+psycopg://" not in raw_ini

    cfg = Config(str(ALEMBIC_INI_PATH))
    assert cfg.get_main_option("sqlalchemy.url") is None
    assert cfg.get_main_option("timezone") == "UTC"

    script_dir = ScriptDirectory.from_config(cfg)
    assert Path(script_dir.dir).resolve() == ALEMBIC_DIR.resolve()
    assert Path(script_dir.versions).resolve() == (ALEMBIC_DIR / "versions").resolve()


def test_alembic_offline_mode_uses_app_config_and_hides_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_password = "p@ss:w/rd?#%123!"
    fake_settings = Settings(
        _env_file=None,
        db_host="127.0.0.1",
        db_port=5432,
        db_name="researchpilot",
        db_user="researchpilot_app",
        db_password=SecretStr(secret_password),
    )
    monkeypatch.setattr("app.core.config.get_settings", lambda: fake_settings)

    cfg = Config(str(ALEMBIC_INI_PATH))
    script_dir = ScriptDirectory.from_config(cfg)
    output = io.StringIO()
    captured: dict[str, Any] = {}

    def capture_offline(_rev: Any, context: Any) -> list[Any]:
        captured["dialect_name"] = context.dialect.name
        captured["opts"] = dict(context.opts)
        return []

    with EnvironmentContext(
        cfg,
        script_dir,
        fn=capture_offline,
        as_sql=True,
        output_buffer=output,
    ):
        script_dir.run_env()

    assert captured["dialect_name"] == "postgresql"
    opts = captured["opts"]
    assert opts["compare_type"] is True
    assert opts["compare_server_default"] is True
    assert opts["include_schemas"] is False

    target_metadata = opts["target_metadata"]
    assert "documents" in target_metadata.tables
    assert "document_pages" in target_metadata.tables
    assert "document_chunks" in target_metadata.tables
    assert "document_chunk_pages" in target_metadata.tables
    assert target_metadata.naming_convention == NAMING_CONVENTION

    # Verify custom UTCDateTime and pgvector Vector render cleanly
    render_item = opts["render_item"]
    assert render_item("type", UTCDateTime(), None) == "sa.DateTime(timezone=True)"
    fake_autogen = type("FakeAutogen", (), {"imports": set()})()
    assert (
        render_item("type", Vector(384), fake_autogen)
        == "pgvector.sqlalchemy.Vector(384)"
    )
    assert "import pgvector.sqlalchemy" in fake_autogen.imports
    assert render_item("type", object(), None) is False

    # Verify credentials are never exposed in offline output
    emitted_sql = output.getvalue()
    assert secret_password not in emitted_sql


def test_alembic_online_mode_autogenerate_detects_models_and_constraints() -> None:
    cfg = Config(str(ALEMBIC_INI_PATH))
    script_dir = ScriptDirectory.from_config(cfg)

    engine = create_engine("sqlite:///:memory:")
    captured: dict[str, Any] = {}

    def capture_online(_rev: Any, context: Any) -> list[Any]:
        target_metadata = context.opts["target_metadata"]
        captured["opts"] = dict(context.opts)
        migration_script = produce_migrations(context, target_metadata)
        autogen_context = AutogenContext(context, opts=context.opts)
        captured["rendered_upgrade"] = _render_cmd_body(
            migration_script.upgrade_ops,
            autogen_context,
        )
        return []

    try:
        with engine.connect() as connection:
            cfg.attributes["connection"] = connection
            with EnvironmentContext(
                cfg,
                script_dir,
                fn=capture_online,
            ):
                script_dir.run_env()
    finally:
        engine.dispose()

    opts = captured["opts"]
    assert opts["compare_type"] is True
    assert opts["compare_server_default"] is True
    assert "documents" in opts["target_metadata"].tables
    assert "document_pages" in opts["target_metadata"].tables

    rendered = captured["rendered_upgrade"]
    assert "op.create_table('documents'" in rendered
    assert "op.create_table('document_pages'" in rendered
    assert "ix_documents_sha256_hash" in rendered
    assert "ix_documents_status_created_at" in rendered
    assert "ix_documents_created_at" in rendered
    assert "uq_document_pages_document_id_page_number" in rendered
    assert "ondelete='CASCADE'" in rendered
    assert "sa.DateTime(timezone=True)" in rendered
    assert "UTCDateTime" not in rendered


def test_requirements_txt_includes_compatible_alembic_constraint() -> None:
    lines = [
        line.strip()
        for line in REQUIREMENTS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    alembic_lines = [line for line in lines if line.lower().startswith("alembic")]

    assert len(alembic_lines) == 1
    req = Requirement(alembic_lines[0])
    assert req.name == "alembic"
    assert req.specifier.contains(alembic.__version__)
