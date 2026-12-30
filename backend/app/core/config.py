"""Application configuration loaded from environment variables and the root `.env` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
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
    upload_multipart_overhead_bytes: int = Field(
        default=64 * 1024,
        ge=1024,
        le=1024 * 1024,
    )
    max_pdf_pages: int = Field(default=500, ge=1)
    max_pdf_page_chars: int = Field(default=200_000, ge=1)
    max_pdf_extracted_chars: int = Field(default=5_000_000, ge=1)

    # Chunking and embedding settings (aligned to BAAI/bge-small-en-v1.5)
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = Field(default=384, ge=1)
    embedding_max_seq_length: int = Field(default=512, ge=1)
    embedding_batch_size: int = Field(default=32, ge=1)
    embedding_normalize: bool = True
    embedding_device: str | None = None
    chunk_target_tokens: int = Field(default=360, ge=1)
    chunk_max_tokens: int = Field(default=450, ge=1)
    chunk_overlap_tokens: int = Field(default=64, ge=0)

    # Hybrid retrieval settings
    retrieval_default_top_k: int = Field(default=10, ge=1)
    retrieval_max_top_k: int = Field(default=50, ge=1)
    retrieval_candidate_multiplier: int = Field(default=3, ge=1)
    retrieval_rrf_k: int = Field(default=60, ge=1)
    retrieval_hnsw_ef_search: int = Field(default=64, ge=1, le=1000)

    # Cross-encoder reranking settings (disabled by default for baseline evaluation)
    reranker_enabled: bool = False
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_batch_size: int = Field(default=16, ge=1)
    reranker_max_length: int = Field(default=512, ge=1, le=512)
    reranker_candidate_limit: int = Field(default=20, ge=1, le=200)
    reranker_device: str | None = None

    # LLM and grounded answer generation settings
    llm_provider: Literal["gemini"] = "gemini"
    gemini_api_key: SecretStr | None = Field(default=None)
    llm_model: str = "gemini-2.5-flash"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0, allow_inf_nan=False)
    llm_max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0, le=120.0, allow_inf_nan=False)
    qa_default_top_k: int = Field(default=8, ge=1)
    qa_max_context_chunks: int = Field(default=8, ge=1, le=50)
    qa_max_context_tokens: int = Field(default=3000, ge=256, le=32000)

    @field_validator("reranker_model_name")
    @classmethod
    def _normalize_reranker_model_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("reranker_model_name must not be empty.")
        return cleaned

    @field_validator("reranker_device")
    @classmethod
    def _normalize_reranker_device(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalize_llm_provider(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def _normalize_gemini_api_key(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, SecretStr):
            cleaned = value.get_secret_value().strip()
            return SecretStr(cleaned) if cleaned else None
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned or None
        return value

    @field_validator("llm_model")
    @classmethod
    def _normalize_llm_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("llm_model must not be empty.")
        return cleaned

    @model_validator(mode="after")
    def _validate_chunking_and_embedding_limits(self) -> Self:
        if self.chunk_overlap_tokens >= self.chunk_target_tokens:
            raise ValueError(
                "chunk_overlap_tokens must be strictly less than chunk_target_tokens."
            )
        if self.chunk_target_tokens > self.chunk_max_tokens:
            raise ValueError(
                "chunk_target_tokens must be less than or equal to chunk_max_tokens."
            )
        if self.chunk_max_tokens > self.embedding_max_seq_length:
            raise ValueError(
                "chunk_max_tokens must not exceed embedding_max_seq_length."
            )
        if self.retrieval_default_top_k > self.retrieval_max_top_k:
            raise ValueError(
                "retrieval_default_top_k must not exceed retrieval_max_top_k."
            )
        if (
            self.reranker_enabled
            and self.retrieval_default_top_k > self.reranker_candidate_limit
        ):
            raise ValueError(
                "retrieval_default_top_k must not exceed reranker_candidate_limit "
                "when reranker_enabled is True."
            )
        if self.qa_default_top_k > self.retrieval_max_top_k:
            raise ValueError(
                "qa_default_top_k must not exceed retrieval_max_top_k."
            )
        if (
            self.reranker_enabled
            and self.qa_default_top_k > self.reranker_candidate_limit
        ):
            raise ValueError(
                "qa_default_top_k must not exceed reranker_candidate_limit "
                "when reranker_enabled is True."
            )
        if self.max_pdf_page_chars > self.max_pdf_extracted_chars:
            raise ValueError(
                "max_pdf_page_chars must not exceed max_pdf_extracted_chars."
            )
        return self

    @property
    def max_upload_request_bytes(self) -> int:
        """Maximum raw HTTP body size allowed for PDF uploads (file + multipart framing)."""
        return self.max_upload_size_bytes + self.upload_multipart_overhead_bytes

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
