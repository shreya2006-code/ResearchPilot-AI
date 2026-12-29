"""Unit tests for DocumentChunk and DocumentChunkPage models, constraints, and DDL."""

from __future__ import annotations

import uuid
from collections.abc import Generator
from datetime import timezone

import pytest
from pydantic import ValidationError
from sqlalchemy import Engine, create_engine, delete, event, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.schema import CreateIndex, CreateTable

from app.core.config import Settings
from app.core.database import get_metadata
from app.models import (
    EMBEDDING_DIMENSION,
    Document,
    DocumentChunk,
    DocumentChunkPage,
    DocumentPage,
    DocumentStatus,
)

SAMPLE_SHA256 = "c" * 64


@pytest.fixture
def db_engine() -> Generator[Engine, None, None]:
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    metadata = get_metadata()
    metadata.create_all(engine)
    try:
        yield engine
    finally:
        metadata.drop_all(engine)
        engine.dispose()


@pytest.fixture
def db_session(db_engine: Engine) -> Generator[Session, None, None]:
    factory = sessionmaker(
        bind=db_engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )
    session = factory()
    try:
        yield session
    finally:
        session.close()


def _create_document_with_pages(
    session: Session,
    page_texts: list[str],
) -> tuple[Document, list[DocumentPage]]:
    token = uuid.uuid4().hex
    doc = Document(
        original_filename="research_paper.pdf",
        stored_filename=f"{token}.pdf",
        storage_path=f"data/uploads/{token}.pdf",
        file_size_bytes=4096,
        sha256_hash=SAMPLE_SHA256,
        status=DocumentStatus.COMPLETED,
        page_count=len(page_texts),
    )
    pages = [
        DocumentPage(
            page_number=idx,
            extracted_text=text,
            char_count=len(text),
        )
        for idx, text in enumerate(page_texts, start=1)
    ]
    doc.pages.extend(pages)
    session.add(doc)
    session.commit()
    return doc, pages


def test_chunk_settings_defaults_and_validation() -> None:
    settings = Settings(_env_file=None)
    assert settings.embedding_model_name == "BAAI/bge-small-en-v1.5"
    assert settings.embedding_dimension == 384
    assert settings.embedding_max_seq_length == 512
    assert settings.chunk_target_tokens == 360
    assert settings.chunk_max_tokens == 450
    assert settings.chunk_overlap_tokens == 64
    assert settings.embedding_batch_size == 32
    assert settings.embedding_normalize is True

    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_overlap_tokens=360, chunk_target_tokens=360)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_target_tokens=460, chunk_max_tokens=450)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_max_tokens=600, embedding_max_seq_length=512)


def test_metadata_registers_chunk_tables_and_postgresql_ddl() -> None:
    metadata = get_metadata()
    assert "document_chunks" in metadata.tables
    assert "document_chunk_pages" in metadata.tables

    pg_dialect = postgresql.dialect()
    chunks_ddl = str(CreateTable(DocumentChunk.__table__).compile(dialect=pg_dialect))
    chunk_pages_ddl = str(
        CreateTable(DocumentChunkPage.__table__).compile(dialect=pg_dialect)
    )
    index_ddls = [
        str(CreateIndex(ix).compile(dialect=pg_dialect))
        for ix in DocumentChunk.__table__.indexes
    ]

    assert "embedding VECTOR(384)" in chunks_ddl
    assert "ON DELETE CASCADE" in chunks_ddl
    assert "uq_document_chunks_document_id_chunk_index" in chunks_ddl
    assert "ON DELETE CASCADE" in chunk_pages_ddl
    assert any(
        "USING hnsw (embedding vector_cosine_ops)" in ddl
        and "WITH (m = 16, ef_construction = 64)" in ddl
        and "WHERE embedding IS NOT NULL" in ddl
        for ddl in index_ddls
    )
    assert any("ix_document_chunks_document_id_page_start" in ddl for ddl in index_ddls)


def test_chunk_and_cross_page_provenance_persistence_and_cascade(
    db_session: Session,
) -> None:
    doc, pages = _create_document_with_pages(
        db_session,
        ["Page 1 text content", "Page 2 text content"],
    )
    vector = [0.01] * EMBEDDING_DIMENSION
    chunk = DocumentChunk(
        document_id=doc.id,
        chunk_index=0,
        content="Page 1 text content\n\nPage 2 text content",
        token_count=10,
        char_count=40,
        page_start=1,
        page_end=2,
        embedding=vector,
        embedding_model="BAAI/bge-small-en-v1.5",
    )
    chunk.page_spans.extend(
        [
            DocumentChunkPage(
                document_page_id=pages[0].id,
                page_number=1,
                char_start=0,
                char_end=19,
            ),
            DocumentChunkPage(
                document_page_id=pages[1].id,
                page_number=2,
                char_start=0,
                char_end=19,
            ),
        ]
    )
    db_session.add(chunk)
    db_session.commit()
    db_session.expire_all()

    loaded = db_session.get(Document, doc.id)
    assert loaded is not None
    assert len(loaded.chunks) == 1
    loaded_chunk = loaded.chunks[0]
    assert loaded_chunk.page_start == 1
    assert loaded_chunk.page_end == 2
    assert loaded_chunk.created_at.tzinfo == timezone.utc
    assert len(loaded_chunk.embedding or []) == EMBEDDING_DIMENSION
    assert [span.page_number for span in loaded_chunk.page_spans] == [1, 2]
    assert "DocumentChunk" in repr(loaded_chunk)
    assert "DocumentChunkPage" in repr(loaded_chunk.page_spans[0])

    # Deleting the parent Document cascades to chunks and chunk_pages via DB FK.
    db_session.execute(delete(Document).where(Document.id == doc.id))
    db_session.commit()
    db_session.expire_all()

    assert db_session.scalars(select(DocumentChunk)).all() == []
    assert db_session.scalars(select(DocumentChunkPage)).all() == []


def test_chunk_unique_and_check_constraints(db_session: Session) -> None:
    doc, pages = _create_document_with_pages(db_session, ["Sample page text"])

    valid_chunk = DocumentChunk(
        document_id=doc.id,
        chunk_index=0,
        content="Sample page text",
        token_count=3,
        char_count=16,
        page_start=1,
        page_end=1,
    )
    db_session.add(valid_chunk)
    db_session.commit()

    # Duplicate (document_id, chunk_index) must fail
    db_session.add(
        DocumentChunk(
            document_id=doc.id,
            chunk_index=0,
            content="Duplicate index",
            token_count=2,
            char_count=15,
            page_start=1,
            page_end=1,
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # page_end < page_start must fail
    db_session.add(
        DocumentChunk(
            document_id=doc.id,
            chunk_index=1,
            content="Invalid page range",
            token_count=3,
            char_count=18,
            page_start=2,
            page_end=1,
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # char_end <= char_start on DocumentChunkPage must fail
    db_session.add(
        DocumentChunkPage(
            chunk_id=valid_chunk.id,
            document_page_id=pages[0].id,
            page_number=1,
            char_start=5,
            char_end=5,
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()
