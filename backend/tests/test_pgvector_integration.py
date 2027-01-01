"""Opt-in PostgreSQL + pgvector and real model integration tests.

Skipped by default so standard `pytest` runs remain fast, offline, and safe
against live databases. Enable explicitly with environment variables:
  - RUN_PGVECTOR_INTEGRATION_TESTS=1  (tests live PostgreSQL 19 + pgvector inside a rolled-back transaction)
  - RUN_MODEL_INTEGRATION_TESTS=1     (loads BAAI/bge-small-en-v1.5 and verifies 384-dim semantic ordering)
"""

from __future__ import annotations

import math
import os
import uuid

import pytest
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import create_database_engine
from app.models import (
    EMBEDDING_DIMENSION,
    Document,
    DocumentChunk,
    DocumentChunkPage,
    DocumentPage,
    DocumentStatus,
)
from app.rag.bm25_retriever import BM25Retriever
from app.rag.embeddings import SentenceTransformerEmbeddingProvider
from app.rag.semantic_retriever import SemanticRetriever


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_PGVECTOR_INTEGRATION_TESTS") != "1",
    reason="Set RUN_PGVECTOR_INTEGRATION_TESTS=1 to run live PostgreSQL pgvector tests.",
)
def test_postgresql_pgvector_hnsw_index_and_cosine_similarity_query() -> None:
    """Verify pgvector cosine distance queries and HNSW index inside a rolled-back transaction."""
    settings = get_settings()
    engine = create_database_engine(settings)

    try:
        with engine.connect() as connection:
            transaction = connection.begin()
            try:
                # Confirm HNSW index exists in pg_indexes
                index_def = connection.execute(
                    text(
                        "SELECT indexdef FROM pg_indexes "
                        "WHERE tablename = 'document_chunks' "
                        "AND indexname = 'ix_document_chunks_embedding_hnsw'"
                    )
                ).scalar_one_or_none()
                assert index_def is not None
                assert "USING hnsw" in index_def
                assert "vector_cosine_ops" in index_def

                with Session(bind=connection) as session:
                    token = uuid.uuid4().hex
                    doc = Document(
                        original_filename="pgvector_integration.pdf",
                        stored_filename=f"{token}.pdf",
                        storage_path=f"data/uploads/{token}.pdf",
                        file_size_bytes=1024,
                        sha256_hash=token.ljust(64, "0")[:64],
                        status=DocumentStatus.COMPLETED,
                        page_count=1,
                    )
                    page = DocumentPage(
                        page_number=1,
                        extracted_text="Attention mechanisms and database indexes.",
                        char_count=42,
                    )
                    doc.pages.append(page)
                    session.add(doc)
                    session.flush()

                    vec_near = [0.0] * EMBEDDING_DIMENSION
                    vec_near[0] = 1.0
                    vec_far = [0.0] * EMBEDDING_DIMENSION
                    vec_far[1] = 1.0

                    chunk_near = DocumentChunk(
                        document_id=doc.id,
                        chunk_index=0,
                        content="Attention mechanisms",
                        token_count=2,
                        char_count=20,
                        page_start=1,
                        page_end=1,
                        embedding=vec_near,
                        embedding_model="BAAI/bge-small-en-v1.5",
                    )
                    chunk_near.page_spans.append(
                        DocumentChunkPage(
                            document_page_id=page.id,
                            page_number=1,
                            char_start=0,
                            char_end=20,
                        )
                    )
                    chunk_far = DocumentChunk(
                        document_id=doc.id,
                        chunk_index=1,
                        content="Database indexes",
                        token_count=2,
                        char_count=16,
                        page_start=1,
                        page_end=1,
                        embedding=vec_far,
                        embedding_model="BAAI/bge-small-en-v1.5",
                    )
                    chunk_far.page_spans.append(
                        DocumentChunkPage(
                            document_page_id=page.id,
                            page_number=1,
                            char_start=25,
                            char_end=41,
                        )
                    )
                    session.add_all([chunk_near, chunk_far])
                    session.flush()

                    results = session.scalars(
                        select(DocumentChunk)
                        .where(DocumentChunk.document_id == doc.id)
                        .order_by(DocumentChunk.embedding.cosine_distance(vec_near))
                        .limit(2)
                    ).all()

                    assert [r.chunk_index for r in results] == [0, 1]
            finally:
                transaction.rollback()
    finally:
        engine.dispose()


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_MODEL_INTEGRATION_TESTS") != "1",
    reason="Set RUN_MODEL_INTEGRATION_TESTS=1 to run real BAAI/bge-small-en-v1.5 inference tests.",
)
def test_real_bge_small_embedding_dimensions_and_semantic_ordering() -> None:
    provider = SentenceTransformerEmbeddingProvider(
        model_name="BAAI/bge-small-en-v1.5",
        dimension=384,
        batch_size=32,
        normalize_embeddings=True,
    )

    passages = [
        "Scaled dot-product self-attention computes weights over transformer tokens.",
        "Sourdough bread fermentation relies on wild yeast and lactic acid bacteria.",
    ]
    passage_vecs = provider.embed_texts(passages)
    query_vec = provider.embed_query("How does transformer attention work?")

    assert len(query_vec) == 384
    for vec in [*passage_vecs, query_vec]:
        assert len(vec) == 384
        assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, rel_tol=1e-4)

    sim_relevant = sum(a * b for a, b in zip(query_vec, passage_vecs[0]))
    sim_irrelevant = sum(a * b for a, b in zip(query_vec, passage_vecs[1]))
    assert sim_relevant > sim_irrelevant


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_PGVECTOR_INTEGRATION_TESTS") != "1",
    reason="Set RUN_PGVECTOR_INTEGRATION_TESTS=1 to run live PostgreSQL BM25 tests.",
)
def test_postgresql_bm25_retriever_fingerprint_provenance_and_cascade_invalidation() -> None:
    """Verify BM25Retriever end-to-end on live PostgreSQL inside a rolled-back transaction."""
    from sqlalchemy import delete

    settings = get_settings()
    engine = create_database_engine(settings)

    try:
        with engine.connect() as connection:
            transaction = connection.begin()
            try:
                with Session(bind=connection) as session:
                    token_a = uuid.uuid4().hex
                    doc_a = Document(
                        original_filename="pg_bm25_a.pdf",
                        stored_filename=f"{token_a}.pdf",
                        storage_path=f"data/uploads/{token_a}.pdf",
                        file_size_bytes=1024,
                        sha256_hash=token_a.ljust(64, "0")[:64],
                        status=DocumentStatus.COMPLETED,
                        page_count=2,
                    )
                    page_a1 = DocumentPage(
                        page_number=1,
                        extracted_text="FlashAttention-2 improves GPU occupancy.",
                        char_count=40,
                    )
                    doc_a.pages.append(page_a1)
                    session.add(doc_a)
                    session.flush()

                    chunk_a = DocumentChunk(
                        document_id=doc_a.id,
                        chunk_index=0,
                        content="FlashAttention-2 improves GPU occupancy.",
                        token_count=5,
                        char_count=40,
                        page_start=1,
                        page_end=1,
                    )
                    chunk_a.page_spans.append(
                        DocumentChunkPage(
                            document_page_id=page_a1.id,
                            page_number=1,
                            char_start=0,
                            char_end=40,
                        )
                    )
                    session.add(chunk_a)
                    session.flush()

                    retriever = BM25Retriever()
                    hits = retriever.search(
                        session,
                        "FlashAttention-2",
                        top_k=5,
                        document_ids=[doc_a.id],
                    )
                    assert len(hits) == 1
                    assert hits[0].rank == 1
                    assert hits[0].score > 0.0
                    assert hits[0].chunk.original_filename == "pg_bm25_a.pdf"
                    assert hits[0].chunk.page_spans[0].page_number == 1
                    assert retriever.rebuild_count == 1

                    # Deleting doc_a cascades and auto-refreshes BM25 snapshot
                    session.execute(delete(Document).where(Document.id == doc_a.id))
                    session.flush()
                    assert (
                        retriever.search(
                            session,
                            "FlashAttention-2",
                            top_k=5,
                            document_ids=[doc_a.id],
                        )
                        == []
                    )
                    assert retriever.rebuild_count == 2
            finally:
                transaction.rollback()
    finally:
        engine.dispose()


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_PGVECTOR_INTEGRATION_TESTS") != "1",
    reason="Set RUN_PGVECTOR_INTEGRATION_TESTS=1 to run live PostgreSQL semantic retrieval tests.",
)
def test_postgresql_semantic_retriever_cosine_distance_filtering_and_provenance() -> None:
    """Verify SemanticRetriever live on PostgreSQL 19 + pgvector inside a rolled-back transaction."""

    class DeterministicProvider:
        def __init__(self, query_vec: list[float]) -> None:
            self._query_vec = query_vec

        @property
        def model_name(self) -> str:
            return "BAAI/bge-small-en-v1.5"

        @property
        def dimension(self) -> int:
            return EMBEDDING_DIMENSION

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [self._query_vec for _ in texts]

        def embed_query(self, query: str) -> list[float]:
            return list(self._query_vec)

    query_vec = [0.0] * EMBEDDING_DIMENSION
    query_vec[0] = 1.0
    near_vec = [0.8, 0.6] + [0.0] * (EMBEDDING_DIMENSION - 2)
    far_vec = [0.0] * EMBEDDING_DIMENSION
    far_vec[1] = 1.0

    settings = get_settings()
    engine = create_database_engine(settings)

    try:
        with engine.connect() as connection:
            transaction = connection.begin()
            try:
                with Session(bind=connection) as session:
                    tok_a = uuid.uuid4().hex
                    doc_a = Document(
                        original_filename="pg_semantic_a.pdf",
                        stored_filename=f"{tok_a}.pdf",
                        storage_path=f"data/uploads/{tok_a}.pdf",
                        file_size_bytes=1024,
                        sha256_hash=tok_a.ljust(64, "1")[:64],
                        status=DocumentStatus.COMPLETED,
                        page_count=2,
                    )
                    page_a1 = DocumentPage(
                        page_number=1,
                        extracted_text="Semantic near chunk part one.",
                        char_count=29,
                    )
                    page_a2 = DocumentPage(
                        page_number=2,
                        extracted_text="Semantic near chunk part two.",
                        char_count=29,
                    )
                    doc_a.pages.extend([page_a1, page_a2])

                    tok_b = uuid.uuid4().hex
                    doc_b = Document(
                        original_filename="pg_semantic_b.pdf",
                        stored_filename=f"{tok_b}.pdf",
                        storage_path=f"data/uploads/{tok_b}.pdf",
                        file_size_bytes=1024,
                        sha256_hash=tok_b.ljust(64, "2")[:64],
                        status=DocumentStatus.COMPLETED,
                        page_count=1,
                    )
                    page_b1 = DocumentPage(
                        page_number=1,
                        extracted_text="Orthogonal chunk text.",
                        char_count=22,
                    )
                    doc_b.pages.append(page_b1)

                    tok_failed = uuid.uuid4().hex
                    doc_failed = Document(
                        original_filename="pg_semantic_failed.pdf",
                        stored_filename=f"{tok_failed}.pdf",
                        storage_path=f"data/uploads/{tok_failed}.pdf",
                        file_size_bytes=1024,
                        sha256_hash=tok_failed.ljust(64, "3")[:64],
                        status=DocumentStatus.FAILED,
                        page_count=1,
                    )
                    page_f1 = DocumentPage(
                        page_number=1,
                        extracted_text="Failed document exact vector.",
                        char_count=29,
                    )
                    doc_failed.pages.append(page_f1)

                    session.add_all([doc_a, doc_b, doc_failed])
                    session.flush()

                    chunk_near = DocumentChunk(
                        document_id=doc_a.id,
                        chunk_index=0,
                        content="Semantic near chunk part one.\n\nSemantic near chunk part two.",
                        token_count=10,
                        char_count=60,
                        page_start=1,
                        page_end=2,
                        embedding=near_vec,
                        embedding_model="BAAI/bge-small-en-v1.5",
                    )
                    chunk_near.page_spans.extend(
                        [
                            DocumentChunkPage(
                                document_page_id=page_a1.id,
                                page_number=1,
                                char_start=0,
                                char_end=29,
                            ),
                            DocumentChunkPage(
                                document_page_id=page_a2.id,
                                page_number=2,
                                char_start=0,
                                char_end=29,
                            ),
                        ]
                    )
                    chunk_null = DocumentChunk(
                        document_id=doc_a.id,
                        chunk_index=1,
                        content="Chunk without embedding.",
                        token_count=3,
                        char_count=24,
                        page_start=1,
                        page_end=1,
                        embedding=None,
                        embedding_model=None,
                    )
                    chunk_wrong_model = DocumentChunk(
                        document_id=doc_a.id,
                        chunk_index=2,
                        content="Chunk from mismatched embedding model.",
                        token_count=5,
                        char_count=38,
                        page_start=1,
                        page_end=1,
                        embedding=query_vec,
                        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
                    )
                    chunk_far = DocumentChunk(
                        document_id=doc_b.id,
                        chunk_index=0,
                        content="Orthogonal chunk text.",
                        token_count=3,
                        char_count=22,
                        page_start=1,
                        page_end=1,
                        embedding=far_vec,
                        embedding_model="BAAI/bge-small-en-v1.5",
                    )
                    chunk_far.page_spans.append(
                        DocumentChunkPage(
                            document_page_id=page_b1.id,
                            page_number=1,
                            char_start=0,
                            char_end=22,
                        )
                    )
                    chunk_failed = DocumentChunk(
                        document_id=doc_failed.id,
                        chunk_index=0,
                        content="Failed document exact vector.",
                        token_count=4,
                        char_count=29,
                        page_start=1,
                        page_end=1,
                        embedding=query_vec,
                        embedding_model="BAAI/bge-small-en-v1.5",
                    )
                    session.add_all(
                        [
                            chunk_near,
                            chunk_null,
                            chunk_wrong_model,
                            chunk_far,
                            chunk_failed,
                        ]
                    )
                    session.flush()

                    retriever = SemanticRetriever(
                        DeterministicProvider(query_vec),
                        hnsw_ef_search=64,
                    )

                    # 1. Filtered search across doc_a, doc_b, and doc_failed:
                    # excludes FAILED doc, NULL embedding, and mismatched embedding_model.
                    hits = retriever.search(
                        session,
                        "semantic search test",
                        top_k=5,
                        document_ids=[doc_a.id, doc_b.id, doc_failed.id],
                    )
                    assert len(hits) == 2
                    assert [h.rank for h in hits] == [1, 2]
                    assert [h.chunk.chunk_id for h in hits] == [chunk_near.id, chunk_far.id]
                    assert math.isclose(hits[0].score, 0.8, rel_tol=1e-5)
                    assert math.isclose(hits[1].score, 0.0, abs_tol=1e-5)
                    assert hits[0].chunk.original_filename == "pg_semantic_a.pdf"
                    assert [s.page_number for s in hits[0].chunk.page_spans] == [1, 2]

                    # Verify actual PostgreSQL session GUC settings after filtered search
                    ef_after_filtered = session.execute(
                        text("SELECT current_setting('hnsw.ef_search')")
                    ).scalar_one()
                    assert int(ef_after_filtered) == 64

                    iterative_after_filtered = session.execute(
                        text("SELECT current_setting('hnsw.iterative_scan', true)")
                    ).scalar_one()
                    if iterative_after_filtered is not None:
                        assert iterative_after_filtered == "relaxed_order"

                    # 2. Single-document filter restricted to doc_b excludes doc_a
                    doc_b_hits = retriever.search(
                        session,
                        "semantic search test",
                        top_k=5,
                        document_ids=[doc_b.id],
                    )
                    assert len(doc_b_hits) == 1
                    assert doc_b_hits[0].rank == 1
                    assert doc_b_hits[0].chunk.chunk_id == chunk_far.id
                    assert doc_b_hits[0].chunk.document_id == doc_b.id

                    # 3. Subsequent unfiltered search in the SAME transaction resets
                    # hnsw.iterative_scan to 'off' and updates ef_search = max(64, 40*2) = 80
                    retriever.search(session, "semantic search test", top_k=40)
                    ef_after_unfiltered = session.execute(
                        text("SELECT current_setting('hnsw.ef_search')")
                    ).scalar_one()
                    assert int(ef_after_unfiltered) == 80

                    iterative_after_unfiltered = session.execute(
                        text("SELECT current_setting('hnsw.iterative_scan', true)")
                    ).scalar_one()
                    if iterative_after_unfiltered is not None:
                        assert iterative_after_unfiltered == "off"
            finally:
                transaction.rollback()
    finally:
        engine.dispose()


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_PGVECTOR_INTEGRATION_TESTS") != "1",
    reason="Set RUN_PGVECTOR_INTEGRATION_TESTS=1 to run live PostgreSQL concurrency tests.",
)
def test_postgresql_multi_connection_concurrent_indexing_and_delete(tmp_path) -> None:
    """Verify PostgreSQL FOR UPDATE serialization across independent connections/workers."""
    import re
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from sqlalchemy.orm import sessionmaker

    from app.rag.chunker import TokenAwareChunker
    from app.services.concurrency import DocumentLockManager
    from app.services.document_indexing import DocumentIndexingService
    from app.services.document_management import DocumentManagementService
    from app.services.exceptions import DocumentNotFoundError
    from app.services.storage import PDFStorageService

    word_re = re.compile(r"\S+")

    class _SimpleTokenizer:
        def count_tokens(self, value: str) -> int:
            return len(word_re.findall(value))

        def split_by_tokens(self, value: str, max_tokens: int) -> list[tuple[str, int, int]]:
            matches = list(word_re.finditer(value))
            return [
                (
                    value[matches[i].start() : matches[min(i + max_tokens, len(matches)) - 1].end()],
                    matches[i].start(),
                    matches[min(i + max_tokens, len(matches)) - 1].end(),
                )
                for i in range(0, len(matches), max_tokens)
            ]

        def tail_by_tokens(self, value: str, max_tokens: int) -> tuple[str, int, int] | None:
            matches = list(word_re.finditer(value))
            if not matches:
                return None
            window = matches[-max_tokens:]
            return (value[window[0].start() : window[-1].end()], window[0].start(), window[-1].end())

    class _FixedEmbedder:
        model_name = "BAAI/bge-small-en-v1.5"
        dimension = EMBEDDING_DIMENSION

        def __init__(self, hook=None) -> None:
            self._hook = hook

        def embed_texts(self, texts):
            if self._hook is not None:
                self._hook()
            return [[1.0 if i == 0 else 0.0 for i in range(EMBEDDING_DIMENSION)] for _ in texts]

        def embed_query(self, query: str):
            return self.embed_texts([query])[0]

    settings = get_settings()
    engine = create_database_engine(settings)
    factory = sessionmaker(bind=engine, class_=Session, autoflush=False, expire_on_commit=False)
    created_ids: list[uuid.UUID] = []

    try:
        # 1. Two independent connections + separate DocumentLockManagers (simulating 2 workers)
        token_1 = uuid.uuid4().hex
        with factory() as setup_s:
            doc1 = Document(
                original_filename="pg_concurrent_idx.pdf",
                stored_filename=f"{token_1}.pdf",
                storage_path=f"data/uploads/{token_1}.pdf",
                file_size_bytes=512,
                sha256_hash=token_1.ljust(64, "1")[:64],
                status=DocumentStatus.COMPLETED,
                page_count=1,
            )
            doc1.pages.append(
                DocumentPage(
                    page_number=1,
                    extracted_text="PostgreSQL FOR UPDATE concurrent indexing test text.",
                    char_count=52,
                )
            )
            setup_s.add(doc1)
            setup_s.commit()
            doc1_id = doc1.id
            created_ids.append(doc1_id)

        embed_barrier = threading.Barrier(2)

        def run_worker(_idx: int):
            # Separate lock manager per worker -> tests real PG FOR UPDATE serialization
            svc = DocumentIndexingService(
                chunker=TokenAwareChunker(_SimpleTokenizer(), target_tokens=20, max_tokens=30, overlap_tokens=4),
                embedding_provider=_FixedEmbedder(hook=lambda: embed_barrier.wait(timeout=5.0)),
                lock_manager=DocumentLockManager(),
            )
            with factory() as s:
                return svc.index_document(s, doc1_id, force_reindex=False)

        with ThreadPoolExecutor(max_workers=2) as pool:
            r1, r2 = list(pool.map(run_worker, range(2)))

        assert r1.chunk_count >= 1 and r2.chunk_count == r1.chunk_count
        assert r1.reindexed is False and r2.reindexed is False

        # 2. Delete during Phase 2 embedding across separate PG connections -> clean DocumentNotFoundError
        token_2 = uuid.uuid4().hex
        with factory() as setup_s:
            doc2 = Document(
                original_filename="pg_concurrent_del.pdf",
                stored_filename=f"{token_2}.pdf",
                storage_path=f"data/uploads/{token_2}.pdf",
                file_size_bytes=512,
                sha256_hash=token_2.ljust(64, "2")[:64],
                status=DocumentStatus.COMPLETED,
                page_count=1,
            )
            doc2.pages.append(
                DocumentPage(
                    page_number=1,
                    extracted_text="PostgreSQL delete-during-embedding test text.",
                    char_count=45,
                )
            )
            setup_s.add(doc2)
            setup_s.commit()
            doc2_id = doc2.id
            created_ids.append(doc2_id)

        in_embed = threading.Event()
        deleted_evt = threading.Event()

        def del_hook() -> None:
            in_embed.set()
            assert deleted_evt.wait(timeout=5.0)

        idx_svc = DocumentIndexingService(
            chunker=TokenAwareChunker(_SimpleTokenizer(), target_tokens=20, max_tokens=30, overlap_tokens=4),
            embedding_provider=_FixedEmbedder(hook=del_hook),
            lock_manager=DocumentLockManager(),
        )
        mgmt_svc = DocumentManagementService(
            storage=PDFStorageService(upload_dir=tmp_path, max_upload_size_bytes=1024 * 1024)
        )

        caught: list[Exception] = []

        def run_idx() -> None:
            with factory() as s:
                try:
                    idx_svc.index_document(s, doc2_id)
                except Exception as exc:
                    caught.append(exc)

        t = threading.Thread(target=run_idx)
        t.start()
        assert in_embed.wait(timeout=5.0)
        with factory() as del_s:
            mgmt_svc.delete_document(del_s, doc2_id)
        deleted_evt.set()
        t.join(timeout=5.0)

        assert len(caught) == 1 and isinstance(caught[0], DocumentNotFoundError)
        with factory() as verify_s:
            assert verify_s.get(Document, doc2_id) is None
            assert (
                verify_s.scalars(
                    select(DocumentChunk).where(DocumentChunk.document_id == doc2_id)
                ).all()
                == []
            )
    finally:
        with factory() as cleanup_s:
            for cid in created_ids:
                existing = cleanup_s.get(Document, cid)
                if existing is not None:
                    cleanup_s.delete(existing)
            cleanup_s.commit()
        engine.dispose()
