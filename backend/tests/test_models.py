"""Unit tests for Document and DocumentPage SQLAlchemy models (no live DB required)."""

from __future__ import annotations

import uuid
from collections.abc import Generator
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import Engine, create_engine, delete, event, inspect, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError, StatementError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.schema import CreateTable

from app.core.database import Base, get_metadata
from app.models import Document, DocumentPage, DocumentStatus, UTCDateTime, utc_now

SAMPLE_SHA256 = "a" * 64
SAMPLE_SHA256_ALT = "b" * 64


@pytest.fixture
def db_engine() -> Generator[Engine, None, None]:
    """Create an in-memory SQLite engine with foreign key enforcement enabled."""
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
    """Yield a fresh SQLAlchemy Session bound to the in-memory test database."""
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


def _make_document(**overrides: object) -> Document:
    """Build a valid Document instance with sensible test defaults."""
    token = uuid.uuid4().hex
    defaults: dict[str, object] = {
        "original_filename": "attention_is_all_you_need.pdf",
        "stored_filename": f"{token}.pdf",
        "storage_path": f"data/uploads/{token}.pdf",
        "file_size_bytes": 1_048_576,
        "sha256_hash": SAMPLE_SHA256,
    }
    defaults.update(overrides)
    return Document(**defaults)


def test_metadata_registers_document_models_and_exports() -> None:
    metadata = get_metadata()

    assert metadata is Base.metadata
    assert "documents" in metadata.tables
    assert "document_pages" in metadata.tables
    assert Document.__table__.name == "documents"
    assert DocumentPage.__table__.name == "document_pages"
    assert UTCDateTime is not None
    assert callable(utc_now)


def test_postgresql_ddl_uses_native_uuid_timestamptz_and_no_binary_blob() -> None:
    pg_dialect = postgresql.dialect()
    documents_ddl = str(CreateTable(Document.__table__).compile(dialect=pg_dialect))
    pages_ddl = str(CreateTable(DocumentPage.__table__).compile(dialect=pg_dialect))

    assert "id UUID NOT NULL" in documents_ddl
    assert "file_size_bytes BIGINT NOT NULL" in documents_ddl
    assert "created_at TIMESTAMP WITH TIME ZONE" in documents_ddl
    assert "updated_at TIMESTAMP WITH TIME ZONE" in documents_ddl
    assert "CONSTRAINT ck_documents_document_status CHECK" in documents_ddl
    assert "BYTEA" not in documents_ddl.upper()

    assert "id UUID NOT NULL" in pages_ddl
    assert "document_id UUID NOT NULL" in pages_ddl
    assert "ON DELETE CASCADE" in pages_ddl
    assert "uq_document_pages_document_id_page_number" in pages_ddl


def test_documents_indexes_are_defined() -> None:
    index_names = {index.name for index in Document.__table__.indexes}

    assert "ix_documents_sha256_hash" in index_names
    assert "ix_documents_status_created_at" in index_names
    assert "ix_documents_created_at" in index_names


def test_document_creation_defaults_and_utc_timestamps(db_session: Session) -> None:
    doc = _make_document()
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    assert isinstance(doc.id, uuid.UUID)
    assert doc.content_type == "application/pdf"
    assert doc.status is DocumentStatus.PENDING
    assert doc.status == "pending"
    assert doc.page_count is None
    assert doc.error_message is None
    assert doc.created_at.tzinfo == timezone.utc
    assert doc.updated_at.tzinfo == timezone.utc
    assert "Document" in repr(doc)


def test_document_updated_at_changes_and_normalizes_timezone(
    db_session: Session,
) -> None:
    ist_offset = timezone(timedelta(hours=5, minutes=30))
    initial_time = datetime(2026, 1, 15, 12, 0, 0, tzinfo=ist_offset)
    doc = _make_document(created_at=initial_time, updated_at=initial_time)
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    # 12:00 +05:30 must normalize to 06:30 UTC
    assert doc.created_at == datetime(2026, 1, 15, 6, 30, 0, tzinfo=timezone.utc)
    assert doc.created_at.tzinfo == timezone.utc

    doc.status = DocumentStatus.COMPLETED
    doc.page_count = 12
    db_session.commit()
    db_session.refresh(doc)

    assert doc.status is DocumentStatus.COMPLETED
    assert doc.page_count == 12
    assert doc.updated_at.tzinfo == timezone.utc
    assert doc.updated_at > doc.created_at


def test_naive_datetime_is_rejected_by_utc_datetime_type(db_session: Session) -> None:
    naive_dt = datetime(2026, 1, 15, 12, 0, 0)
    doc = _make_document(created_at=naive_dt)
    db_session.add(doc)

    with pytest.raises(StatementError, match="Timezone-aware UTC datetime is required"):
        db_session.commit()
    db_session.rollback()


def test_invalid_status_is_rejected(db_session: Session) -> None:
    doc = _make_document(status="unknown_state")
    db_session.add(doc)

    with pytest.raises((StatementError, LookupError, ValueError)):
        db_session.commit()
    db_session.rollback()


def test_document_pages_relationship_ordering_and_char_count_default(
    db_session: Session,
) -> None:
    doc = _make_document(status=DocumentStatus.COMPLETED, page_count=3)
    page_three = DocumentPage(page_number=3, extracted_text="References")
    page_one = DocumentPage(page_number=1, extracted_text="Abstract text")
    page_two = DocumentPage(page_number=2, extracted_text="Methods section")
    doc.pages.extend([page_three, page_one, page_two])

    db_session.add(doc)
    db_session.commit()
    db_session.expire_all()

    loaded = db_session.get(Document, doc.id)
    assert loaded is not None
    assert [page.page_number for page in loaded.pages] == [1, 2, 3]
    assert loaded.pages[0].char_count == len("Abstract text")
    assert loaded.pages[1].char_count == len("Methods section")
    assert loaded.pages[2].char_count == len("References")
    assert loaded.pages[0].document is loaded
    assert isinstance(loaded.pages[0].id, uuid.UUID)
    assert loaded.pages[0].created_at.tzinfo == timezone.utc
    assert "DocumentPage" in repr(loaded.pages[0])


def test_unique_constraint_on_document_id_and_page_number(
    db_session: Session,
) -> None:
    doc_a = _make_document()
    doc_b = _make_document(sha256_hash=SAMPLE_SHA256_ALT)
    db_session.add_all([doc_a, doc_b])
    db_session.commit()

    # Same page_number on different documents must succeed
    db_session.add_all(
        [
            DocumentPage(document_id=doc_a.id, page_number=1, extracted_text="Doc A p1"),
            DocumentPage(document_id=doc_b.id, page_number=1, extracted_text="Doc B p1"),
        ]
    )
    db_session.commit()

    # Duplicate (document_id, page_number) on the same document must fail
    db_session.add(
        DocumentPage(document_id=doc_a.id, page_number=1, extracted_text="Duplicate p1")
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_unique_constraints_on_stored_filename_and_storage_path(
    db_session: Session,
) -> None:
    doc_1 = _make_document(
        stored_filename="shared.pdf",
        storage_path="data/uploads/unique-1.pdf",
    )
    db_session.add(doc_1)
    db_session.commit()

    duplicate_stored_filename = _make_document(
        stored_filename="shared.pdf",
        storage_path="data/uploads/unique-2.pdf",
    )
    db_session.add(duplicate_stored_filename)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    duplicate_storage_path = _make_document(
        stored_filename="other.pdf",
        storage_path="data/uploads/unique-1.pdf",
    )
    db_session.add(duplicate_storage_path)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_duplicate_sha256_hash_is_allowed_for_service_level_deduplication(
    db_session: Session,
) -> None:
    doc_1 = _make_document(sha256_hash=SAMPLE_SHA256)
    doc_2 = _make_document(sha256_hash=SAMPLE_SHA256)
    db_session.add_all([doc_1, doc_2])
    db_session.commit()

    matches = db_session.scalars(
        select(Document).where(Document.sha256_hash == SAMPLE_SHA256)
    ).all()
    assert len(matches) == 2


@pytest.mark.parametrize(
    "invalid_kwargs",
    [
        {"file_size_bytes": 0},
        {"file_size_bytes": -50},
        {"sha256_hash": "too_short"},
        {"page_count": -1},
    ],
)
def test_document_check_constraints_reject_invalid_values(
    db_session: Session,
    invalid_kwargs: dict[str, object],
) -> None:
    doc = _make_document(**invalid_kwargs)
    db_session.add(doc)

    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


@pytest.mark.parametrize(
    "invalid_page_kwargs",
    [
        {"page_number": 0, "extracted_text": "zero-indexed"},
        {"page_number": -1, "extracted_text": "negative"},
        {"page_number": 1, "extracted_text": "valid", "char_count": -1},
    ],
)
def test_document_page_check_constraints_reject_invalid_values(
    db_session: Session,
    invalid_page_kwargs: dict[str, object],
) -> None:
    doc = _make_document()
    db_session.add(doc)
    db_session.commit()

    page = DocumentPage(document_id=doc.id, **invalid_page_kwargs)
    db_session.add(page)

    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_document_page_requires_existing_document_foreign_key(
    db_session: Session,
) -> None:
    orphan_page = DocumentPage(
        document_id=uuid.uuid4(),
        page_number=1,
        extracted_text="No parent document",
    )
    db_session.add(orphan_page)

    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_orm_delete_and_orphan_removal_cascade_document_pages(
    db_session: Session,
) -> None:
    doc = _make_document()
    page_1 = DocumentPage(page_number=1, extracted_text="Page 1")
    page_2 = DocumentPage(page_number=2, extracted_text="Page 2")
    doc.pages.extend([page_1, page_2])
    db_session.add(doc)
    db_session.commit()

    # Orphan removal deletes page_2 when removed from relationship
    doc.pages.remove(page_2)
    db_session.commit()
    remaining_pages = db_session.scalars(select(DocumentPage)).all()
    assert len(remaining_pages) == 1
    assert remaining_pages[0].page_number == 1

    # Deleting the parent Document deletes all remaining pages
    db_session.delete(doc)
    db_session.commit()
    assert db_session.scalars(select(DocumentPage)).all() == []


def test_database_level_on_delete_cascade_removes_pages(db_session: Session) -> None:
    doc = _make_document()
    doc.pages.append(DocumentPage(page_number=1, extracted_text="Page 1"))
    doc.pages.append(DocumentPage(page_number=2, extracted_text="Page 2"))
    db_session.add(doc)
    db_session.commit()

    # Execute a SQL-level DELETE bypassing ORM cascade to verify DB ON DELETE CASCADE
    db_session.execute(delete(Document).where(Document.id == doc.id))
    db_session.commit()
    db_session.expire_all()

    assert db_session.scalars(select(DocumentPage)).all() == []


def test_relationship_is_mapped_with_expected_cascade_options() -> None:
    mapper = inspect(Document)
    pages_rel = mapper.relationships["pages"]

    assert pages_rel.cascade.delete is True
    assert pages_rel.cascade.delete_orphan is True
    assert pages_rel.passive_deletes is True
