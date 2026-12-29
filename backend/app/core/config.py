"""Application configuration loaded from environment variables and the root `.env` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ROOT_ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Typed application and database settings.

    Database credentials are intentionally never hardcoded; they must be provided
    via environment variables or the project root `.env` file.
    """

    model_config = SettingsConfigDict(
        env_file=ROOT_ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application metadata
    app_name: str = "ResearchPilot AI"
    app_version: str = "0.1.0"
    environment: str = "development"
    debug: bool = False

    # PostgreSQL connection settings (loaded from DB_* environment variables)
    db_host: str | None = Field(default=None)
    db_port: int = Field(default=5432, ge=1, le=65535)
    db_name: str | None = Field(default=None)
    db_user: str | None = Field(default=None)
    db_password: SecretStr | None = Field(default=None)

    # SQLAlchemy connection pool settings
    db_pool_size: int = Field(default=5, ge=1)
    db_max_overflow: int = Field(default=10, ge=0)
    db_pool_timeout: int = Field(default=30, ge=1)
    db_pool_recycle: int = Field(default=1800, ge=0)
    db_connect_timeout: int = Field(default=5, ge=1)
    db_echo: bool = False

    # PDF upload and storage settings
    upload_dir: Path = Field(default=PROJECT_ROOT / "data" / "uploads")
    max_upload_size_bytes: int = Field(default=25 * 1024 * 1024, ge=1)
    upload_chunk_size_bytes: int = Field(default=64 * 1024, ge=1024)

    @property
    def resolved_upload_dir(self) -> Path:
        """Return the absolute upload directory, resolving relative paths against PROJECT_ROOT."""
        if self.upload_dir.is_absolute():
            return self.upload_dir
        return (PROJECT_ROOT / self.upload_dir).resolve()

    def missing_database_settings(self) -> list[str]:
        """Return the names of any required database environment variables that are unset."""
        missing: list[str] = []
        if not self.db_host or not self.db_host.strip():
            missing.append("DB_HOST")
        if not self.db_name or not self.db_name.strip():
            missing.append("DB_NAME")
        if not self.db_user or not self.db_user.strip():
            missing.append("DB_USER")
        if self.db_password is None or self.db_password.get_secret_value() == "":
            missing.append("DB_PASSWORD")
        return missing


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
