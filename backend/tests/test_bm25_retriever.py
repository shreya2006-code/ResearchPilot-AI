"""Comprehensive unit tests for BM25Retriever and scientific text tokenization."""

from __future__ import annotations

import math
import uuid
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from sqlalchemy import Engine, create_engine, delete, event
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.database import get_metadata
from app.models import (
    Document,
    DocumentChunk,
    DocumentChunkPage,
    DocumentPage,
    DocumentStatus,
)
from app.rag import BM25Retriever, tokenize_scientific_text
from app.services.exceptions import InvalidQueryError, RetrievalError


@pytest.fixture
def db_engine() -> Generator[Engine, None, None]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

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
def session_factory(db_engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(
        bind=db_engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )


@pytest.fixture
def db_session(session_factory: sessionmaker[Session]) -> Generator[Session, None, None]:
    session = session_factory()
    try:
        yield session
    finally:
        session.close()


def _seed_document(
    session: Session,
    *,
    filename: str,
    chunks: list[tuple[str, list[tuple[int, int, int]]]],
    status: DocumentStatus = DocumentStatus.COMPLETED,
    chunk_ids: list[uuid.UUID] | None = None,
) -> tuple[Document, list[DocumentPage], list[DocumentChunk]]:
    """Insert a Document with pages, chunks, and exact DocumentChunkPage provenance.

    ``chunks`` is a list of ``(content, [(page_number, char_start, char_end), ...])``.
    """
    token = uuid.uuid4().hex
    all_page_numbers = sorted(
        {page_num for _, spans in chunks for page_num, _, _ in spans}
    ) or [1]

    doc = Document(
        original_filename=filename,
        stored_filename=f"{token}.pdf",
        storage_path=f"data/uploads/{token}.pdf",
        file_size_bytes=4096,
        sha256_hash=token.ljust(64, "a")[:64],
        status=status,
        page_count=max(all_page_numbers),
    )
    pages_by_num: dict[int, DocumentPage] = {}
    for page_num in all_page_numbers:
        page = DocumentPage(
            page_number=page_num,
            extracted_text=f"Source text for {filename} page {page_num}",
            char_count=64,
        )
        doc.pages.append(page)
        pages_by_num[page_num] = page

    session.add(doc)
    session.flush()

    created_chunks: list[DocumentChunk] = []
    for idx, (content, spans) in enumerate(chunks):
        page_nums = [p for p, _, _ in spans]
        chunk_kwargs: dict[str, object] = {
            "document_id": doc.id,
            "chunk_index": idx,
            "content": content,
            "token_count": max(len(content.split()), 1),
            "char_count": len(content),
            "page_start": min(page_nums),
            "page_end": max(page_nums),
        }
        if chunk_ids is not None:
            chunk_kwargs["id"] = chunk_ids[idx]
        chunk = DocumentChunk(**chunk_kwargs)
        chunk.page_spans = [
            DocumentChunkPage(
                document_page_id=pages_by_num[page_num].id,
                page_number=page_num,
                char_start=char_start,
                char_end=char_end,
            )
            for page_num, char_start, char_end in spans
        ]
        created_chunks.append(chunk)

    session.add_all(created_chunks)
    session.commit()
    return doc, list(pages_by_num.values()), created_chunks


# --- 1. Tokenizer tests ---


def test_scientific_tokenizer_normalizes_unicode_and_preserves_identifiers() -> None:
    text = "ﬁne-tuned BGE-small-en-v1.5 with GPT-4, ResNet-50, F1, L2, and multi_head!"
    tokens = tokenize_scientific_text(text)

    # NFKC ligature ﬁ -> fi and compound + sub-component expansion
    assert "fine-tuned" in tokens
    assert "fine" in tokens
    assert "tuned" in tokens

    # Versioned scientific model identifiers and sub-components
    assert "bge-small-en-v1.5" in tokens
    assert "bge" in tokens
    assert "v1.5" in tokens
    assert "gpt-4" in tokens
    assert "gpt" in tokens
    assert "4" in tokens
    assert "resnet-50" in tokens
    assert "resnet" in tokens
    assert "50" in tokens
    assert "f1" in tokens
    assert "l2" in tokens
    assert "multi_head" in tokens
    assert "multi" in tokens
    assert "head" in tokens


def test_scientific_tokenizer_handles_empty_and_punctuation_only() -> None:
    assert tokenize_scientific_text("") == []
    assert tokenize_scientific_text("   ... --- !!! ??? ") == []


# --- 2. Small-corpus, empty-corpus, zero-token, and validation tests ---


def test_single_chunk_exact_match_returns_positive_score(db_session: Session) -> None:
    doc, _, chunks = _seed_document(
        db_session,
        filename="attention.pdf",
        chunks=[("Scaled dot-product self-attention mechanism.", [(1, 0, 44)])],
    )
    retriever = BM25Retriever()

    hits = retriever.search(db_session, "self-attention", top_k=5)

    assert len(hits) == 1
    assert hits[0].rank == 1
    assert hits[0].source == "bm25"
    assert hits[0].score > 0.0
    assert math.isfinite(hits[0].score)
    assert hits[0].chunk.chunk_id == chunks[0].id
    assert hits[0].chunk.document_id == doc.id
    assert hits[0].chunk.original_filename == "attention.pdf"


def test_non_matches_and_punctuation_only_queries_return_empty(
    db_session: Session,
) -> None:
    _seed_document(
        db_session,
        filename="paper.pdf",
        chunks=[("Transformer attention weights and layer normalization.", [(1, 0, 52)])],
    )
    retriever = BM25Retriever()

    assert retriever.search(db_session, "quantum entanglement", top_k=5) == []
    assert retriever.search(db_session, "??? !!! ---", top_k=5) == []


def test_empty_corpus_and_zero_token_corpus_handled_safely(
    db_session: Session,
) -> None:
    retriever = BM25Retriever()

    # Completely empty database
    assert retriever.search(db_session, "attention", top_k=5) == []
    assert retriever.rebuild_count == 1

    # Corpus where all chunks contain only punctuation (zero lexical tokens)
    _seed_document(
        db_session,
        filename="symbols_only.pdf",
        chunks=[("... --- *** !!!", [(1, 0, 15)])],
    )
    assert retriever.search(db_session, "attention", top_k=5) == []
    assert retriever.rebuild_count == 2


@pytest.mark.parametrize(
    "query, top_k, document_ids",
    [
        ("", 5, None),
        ("   \t\n ", 5, None),
        ("attention", 0, None),
        ("attention", -1, None),
        ("attention", True, None),
        ("attention", 5, []),
        ("attention", 5, ["not-a-uuid"]),
        ("attention", 5, "not-a-list"),
    ],
)
def test_bm25_validates_query_top_k_and_document_ids(
    db_session: Session,
    query: str,
    top_k: int,
    document_ids: object,
) -> None:
    retriever = BM25Retriever()

    with pytest.raises(InvalidQueryError):
        retriever.search(
            db_session,
            query,
            top_k=top_k,
            document_ids=document_ids,  # type: ignore[arg-type]
        )


# --- 3. Multi-document ranking, filtering, non-completed docs, and provenance ---


def test_multi_document_ranking_filtering_provenance_and_no_filter_rebuild(
    db_session: Session,
) -> None:
    doc_a, pages_a, chunks_a = _seed_document(
        db_session,
        filename="flashattention.pdf",
        chunks=[
            (
                "FlashAttention uses IO-aware tiling across SRAM and HBM for attention.",
                [(2, 10, 45), (3, 0, 35)],
            ),
            ("Standard baseline training schedule with AdamW optimizer.", [(4, 0, 57)]),
        ],
    )
    doc_b, _, chunks_b = _seed_document(
        db_session,
        filename="lora_paper.pdf",
        chunks=[
            ("LoRA applies low-rank adaptation matrices to attention projections.", [(1, 5, 70)]),
        ],
    )
    # Non-completed documents must be completely excluded
    _seed_document(
        db_session,
        filename="failed_paper.pdf",
        status=DocumentStatus.FAILED,
        chunks=[("FlashAttention FlashAttention FlashAttention failed doc.", [(1, 0, 56)])],
    )
    _seed_document(
        db_session,
        filename="pending_paper.pdf",
        status=DocumentStatus.PENDING,
        chunks=[("FlashAttention pending doc.", [(1, 0, 27)])],
    )

    retriever = BM25Retriever()

    # Global search across all completed docs
    all_hits = retriever.search(db_session, "FlashAttention attention", top_k=5)
    assert retriever.rebuild_count == 1
    assert [h.chunk.chunk_id for h in all_hits] == [chunks_a[0].id, chunks_b[0].id]
    assert [h.rank for h in all_hits] == [1, 2]
    assert all_hits[0].score > all_hits[1].score > 0.0

    # Verify full cross-page provenance on winning chunk
    top_chunk = all_hits[0].chunk
    assert top_chunk.document_id == doc_a.id
    assert top_chunk.original_filename == "flashattention.pdf"
    assert top_chunk.page_start == 2
    assert top_chunk.page_end == 3
    assert [s.page_number for s in top_chunk.page_spans] == [2, 3]
    assert top_chunk.page_spans[0].document_page_id == pages_a[0].id
    assert top_chunk.page_spans[0].char_start == 10
    assert top_chunk.page_spans[0].char_end == 45
    assert top_chunk.page_spans[1].document_page_id == pages_a[1].id
    assert top_chunk.page_spans[1].char_start == 0
    assert top_chunk.page_spans[1].char_end == 35

    # Filtered search restricts strictly to doc_b WITHOUT rebuilding the BM25 corpus
    filtered_hits = retriever.search(
        db_session,
        "attention",
        top_k=5,
        document_ids=[doc_b.id],
    )
    assert retriever.rebuild_count == 1
    assert len(filtered_hits) == 1
    assert filtered_hits[0].rank == 1
    assert filtered_hits[0].chunk.document_id == doc_b.id
    assert filtered_hits[0].chunk.original_filename == "lora_paper.pdf"

    # Filter for a document with no chunks returns [] without rebuilding
    assert (
        retriever.search(db_session, "attention", top_k=5, document_ids=[uuid.uuid4()])
        == []
    )
    assert retriever.rebuild_count == 1


def test_deterministic_tie_breaking_by_chunk_id(db_session: Session) -> None:
    id_low = uuid.UUID("00000000-0000-0000-0000-000000000001")
    id_mid = uuid.UUID("00000000-0000-0000-0000-000000000002")
    id_high = uuid.UUID("00000000-0000-0000-0000-000000000003")

    # Insert in non-sorted UUID order with identical text -> identical BM25 scores
    _seed_document(
        db_session,
        filename="ties.pdf",
        chunks=[
            ("Identical pgvector HNSW recall benchmark.", [(1, 0, 41)]),
            ("Identical pgvector HNSW recall benchmark.", [(2, 0, 41)]),
            ("Identical pgvector HNSW recall benchmark.", [(3, 0, 41)]),
        ],
        chunk_ids=[id_high, id_low, id_mid],
    )

    retriever = BM25Retriever()
    hits = retriever.search(db_session, "pgvector hnsw", top_k=5)

    assert [h.chunk.chunk_id for h in hits] == [id_low, id_mid, id_high]
    assert [h.rank for h in hits] == [1, 2, 3]
    assert math.isclose(hits[0].score, hits[1].score, rel_tol=1e-12)


# --- 4. Cache reuse, invalidation, lifecycle updates, and failure safety ---


def test_cache_reuse_and_automatic_refresh_on_insert_reindex_delete_and_status_change(
    db_session: Session,
) -> None:
    doc_1, pages_1, _ = _seed_document(
        db_session,
        filename="paper_one.pdf",
        chunks=[("Alpha baseline transformer architecture.", [(1, 0, 38)])],
    )
    retriever = BM25Retriever()

    # Initial build + cache reuse
    assert len(retriever.search(db_session, "alpha", top_k=5)) == 1
    assert retriever.rebuild_count == 1
    assert len(retriever.search(db_session, "alpha", top_k=5)) == 1
    assert retriever.rebuild_count == 1

    # 1. New document indexed -> automatic rebuild
    doc_2, _, _ = _seed_document(
        db_session,
        filename="paper_two.pdf",
        chunks=[("Beta diffusion sampling schedule.", [(1, 0, 33)])],
    )
    beta_hits = retriever.search(db_session, "beta", top_k=5)
    assert retriever.rebuild_count == 2
    assert len(beta_hits) == 1
    assert beta_hits[0].chunk.document_id == doc_2.id

    # 2. Force reindex of doc_1 (delete old chunks + insert new chunk with same length/tokens, new UUID)
    new_content = "Gamma baseline transformer architecture."  # exact same char & word count as Alpha!
    assert len(new_content) == len("Alpha baseline transformer architecture.")
    db_session.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc_1.id))
    db_session.flush()
    reindexed_chunk = DocumentChunk(
        document_id=doc_1.id,
        chunk_index=0,
        content=new_content,
        token_count=4,
        char_count=len(new_content),
        page_start=1,
        page_end=1,
    )
    reindexed_chunk.page_spans = [
        DocumentChunkPage(
            document_page_id=pages_1[0].id,
            page_number=1,
            char_start=0,
            char_end=len(new_content),
        )
    ]
    db_session.add(reindexed_chunk)
    db_session.commit()

    assert retriever.search(db_session, "alpha", top_k=5) == []
    assert retriever.rebuild_count == 3
    gamma_hits = retriever.search(db_session, "gamma", top_k=5)
    assert len(gamma_hits) == 1
    assert gamma_hits[0].chunk.chunk_id == reindexed_chunk.id

    # 3. Document status change (COMPLETED -> FAILED) -> automatic rebuild
    doc_1.status = DocumentStatus.FAILED
    db_session.commit()
    assert retriever.search(db_session, "gamma", top_k=5) == []
    assert retriever.rebuild_count == 4

    # 4. Document deletion (ON DELETE CASCADE) -> automatic rebuild
    db_session.execute(delete(Document).where(Document.id == doc_2.id))
    db_session.commit()
    assert retriever.search(db_session, "beta", top_k=5) == []
    assert retriever.rebuild_count == 5

    # 5. Explicit invalidate() forces rebuild even without DB change
    retriever.invalidate()
    assert retriever.search(db_session, "beta", top_k=5) == []
    assert retriever.rebuild_count == 6


def test_concurrent_deletion_between_scoring_and_hydration_returns_contiguous_ranks(
    db_session: Session,
) -> None:
    doc_1, _, chunks_1 = _seed_document(
        db_session,
        filename="vanishing.pdf",
        chunks=[("ResNet-50 ResNet-50 residual blocks.", [(1, 0, 36)])],
    )
    doc_2, _, chunks_2 = _seed_document(
        db_session,
        filename="remaining.pdf",
        chunks=[("ResNet-50 image classification baseline.", [(1, 0, 40)])],
    )
    retriever = BM25Retriever()

    # Warm the snapshot
    initial_hits = retriever.search(db_session, "resnet-50", top_k=5)
    assert [h.chunk.chunk_id for h in initial_hits] == [chunks_1[0].id, chunks_2[0].id]

    # Simulate doc_1 being deleted right after scoring (bypassing fingerprint refresh)
    snapshot = retriever._snapshot
    assert snapshot is not None
    db_session.execute(delete(Document).where(Document.id == doc_1.id))
    db_session.commit()

    scored = retriever._score_snapshot(
        snapshot=snapshot,
        query_tokens=tokenize_scientific_text("resnet-50"),
        allowed_doc_ids=None,
        top_k=5,
    )
    hydrated = retriever._hydrate_candidates(db_session, scored)

    # Stale chunk dropped, remaining chunk gets contiguous rank 1, snapshot invalidated
    assert len(hydrated) == 1
    assert hydrated[0].rank == 1
    assert hydrated[0].chunk.chunk_id == chunks_2[0].id
    assert hydrated[0].chunk.document_id == doc_2.id
    assert retriever._snapshot is None


def test_failed_rebuild_preserves_previous_valid_snapshot(
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_document(
        db_session,
        filename="stable.pdf",
        chunks=[("Transformer attention benchmarks.", [(1, 0, 33)])],
    )
    retriever = BM25Retriever()
    assert len(retriever.search(db_session, "transformer", top_k=5)) == 1
    previous_snapshot = retriever._snapshot
    assert previous_snapshot is not None

    # Add a new document so fingerprint changes, then make _build_snapshot fail
    _seed_document(
        db_session,
        filename="new_doc.pdf",
        chunks=[("Second document triggering rebuild.", [(1, 0, 35)])],
    )

    def failing_build(session: Session, signature: object) -> object:
        raise RetrievalError("Simulated rebuild failure")

    monkeypatch.setattr(retriever, "_build_snapshot", failing_build)

    with pytest.raises(RetrievalError, match="Simulated rebuild failure"):
        retriever.search(db_session, "transformer", top_k=5)

    # Previous valid snapshot must still be intact (never replaced by None or partial state)
    assert retriever._snapshot is previous_snapshot


def test_concurrent_cold_start_and_steady_state_searches_are_thread_safe(
    tmp_path: Path,
) -> None:
    # Use a file-backed SQLite DB with per-thread connections (QueuePool) rather
    # than StaticPool so C sqlite3 connections are never shared across threads.
    db_file = tmp_path / "bm25_concurrent.db"
    engine = create_engine(f"sqlite:///{db_file.as_posix()}")

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    metadata = get_metadata()
    metadata.create_all(engine)
    factory = sessionmaker(
        bind=engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )

    try:
        with factory() as seed_session:
            _seed_document(
                seed_session,
                filename="concurrent_a.pdf",
                chunks=[("FlashAttention memory hierarchy optimization.", [(1, 0, 45)])],
            )
            _seed_document(
                seed_session,
                filename="concurrent_b.pdf",
                chunks=[("Retrieval augmented generation with BM25 and pgvector.", [(1, 0, 54)])],
            )

        retriever = BM25Retriever()

        def run_query(query_text: str) -> list[uuid.UUID]:
            with factory() as thread_session:
                hits = retriever.search(thread_session, query_text, top_k=5)
                return [h.chunk.chunk_id for h in hits]

        queries = ["FlashAttention", "BM25 pgvector"] * 10
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(run_query, queries))

        assert retriever.rebuild_count == 1
        expected_flash = results[0]
        expected_bm25 = results[1]
        assert len(expected_flash) == 1
        assert len(expected_bm25) == 1
        for idx, res in enumerate(results):
            assert res == (expected_flash if idx % 2 == 0 else expected_bm25)
    finally:
        engine.dispose()


def test_bm25_wraps_sqlalchemy_errors_in_retrieval_error(
    db_session: Session,
) -> None:
    retriever = BM25Retriever()

    def broken_execute(*_args: object, **_kwargs: object) -> object:
        raise OperationalError("SELECT", {}, Exception("connection reset"))

    db_session.execute = broken_execute  # type: ignore[method-assign]

    with pytest.raises(RetrievalError, match="BM25"):
        retriever.search(db_session, "attention", top_k=5)


def test_mixed_zero_token_corpus_preserves_index_alignment(
    db_session: Session,
) -> None:
    doc, _, chunks = _seed_document(
        db_session,
        filename="mixed_tokens.pdf",
        chunks=[
            ("... --- !!! ???", [(1, 0, 15)]),
            ("FlashAttention reduces HBM memory bandwidth overhead.", [(2, 0, 53)]),
            ("*** === ~~~", [(3, 0, 11)]),
        ],
    )
    retriever = BM25Retriever()

    hits = retriever.search(db_session, "FlashAttention bandwidth", top_k=5)

    assert len(hits) == 1
    assert hits[0].rank == 1
    assert hits[0].score > 0.0
    assert math.isfinite(hits[0].score)
    assert hits[0].chunk.chunk_id == chunks[1].id
    assert hits[0].chunk.document_id == doc.id
    assert hits[0].chunk.page_start == 2
    assert hits[0].chunk.page_end == 2


def test_document_filtering_preserves_global_idf_score(
    db_session: Session,
) -> None:
    _doc_a, _, _chunks_a = _seed_document(
        db_session,
        filename="doc_a.pdf",
        chunks=[
            ("Transformer retrieval uses attention over scientific abstracts.", [(1, 0, 63)]),
            ("Baseline optimization methods for large language models.", [(2, 0, 56)]),
        ],
    )
    doc_b, _, chunks_b = _seed_document(
        db_session,
        filename="doc_b.pdf",
        chunks=[
            ("Dense retrieval with attention improves recall across papers.", [(1, 0, 61)]),
        ],
    )
    retriever = BM25Retriever()

    global_hits = retriever.search(db_session, "retrieval attention", top_k=5)
    global_scores = {hit.chunk.chunk_id: hit.score for hit in global_hits}
    assert chunks_b[0].id in global_scores
    expected_global_score = global_scores[chunks_b[0].id]

    filtered_hits = retriever.search(
        db_session,
        "retrieval attention",
        top_k=5,
        document_ids=[doc_b.id],
    )
    assert retriever.rebuild_count == 1
    assert len(filtered_hits) == 1
    assert filtered_hits[0].chunk.chunk_id == chunks_b[0].id
    assert math.isclose(
        filtered_hits[0].score,
        expected_global_score,
        rel_tol=1e-12,
    )


def test_top_k_truncation_returns_highest_scoring_hits_in_deterministic_order(
    db_session: Session,
) -> None:
    id_tie_a = uuid.UUID("00000000-0000-0000-0000-000000000010")
    id_tie_b = uuid.UUID("00000000-0000-0000-0000-000000000020")
    id_top = uuid.UUID("00000000-0000-0000-0000-000000000030")
    id_low = uuid.UUID("00000000-0000-0000-0000-000000000040")

    _seed_document(
        db_session,
        filename="truncation.pdf",
        chunks=[
            ("pgvector indexing overview in long background paragraph with extra filler words.", [(1, 0, 80)]),
            ("pgvector pgvector pgvector HNSW.", [(2, 0, 32)]),
            ("pgvector HNSW benchmark.", [(3, 0, 24)]),
            ("pgvector HNSW benchmark.", [(4, 0, 24)]),
        ],
        chunk_ids=[id_low, id_top, id_tie_b, id_tie_a],
    )
    retriever = BM25Retriever()

    hits = retriever.search(db_session, "pgvector HNSW", top_k=2)

    assert len(hits) == 2
    assert [hit.rank for hit in hits] == [1, 2]
    assert [hit.chunk.chunk_id for hit in hits] == [id_top, id_tie_a]
    assert hits[0].score > hits[1].score > 0.0
