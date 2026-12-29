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
