"""Offline end-to-end API workflow tests across the full ResearchPilot AI backend.

Exercises the real FastAPI application, ASGI UploadSizeLimitMiddleware,
PDFStorageService, PyMuPDFExtractor, DocumentIngestionService, TokenAwareChunker,
DocumentIndexingService, DocumentManagementService, BM25Retriever,
HybridRetrievalService (RRF + CrossEncoderReranker), ContextBuilder,
GroundedPromptBuilder, and AnswerGenerationService against an isolated temporary
SQLite database and upload directory.

Notes on offline test doubles:
- Tokenization, 384-dim embeddings, cross-encoder scoring, and Gemini LLM
  generation use deterministic offline doubles (no network or model downloads).
- Because pgvector's ``<=>`` cosine operator is PostgreSQL-specific, semantic
  retrieval reads real persisted SQLite ``DocumentChunk`` + ``DocumentChunkPage``
  rows and computes cosine similarity in Python while enforcing identical
  ``Document.status == COMPLETED``, ``embedding IS NOT NULL``, ``embedding_model``,
  and ``document_ids`` filters. Real pgvector HNSW queries are covered in the
  opt-in live PostgreSQL tests in ``test_pgvector_integration.py``.
"""

from __future__ import annotations

import json
import math
import re
import uuid
from collections.abc import Callable, Generator, Sequence
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.orm import Session, selectinload, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.documents import (
    get_document_indexing_service,
    get_document_ingestion_service,
    get_document_management_service,
)
from app.api.qa import get_answer_generation_service
from app.api.retrieval import get_hybrid_retrieval_service
from app.core.database import get_db, get_metadata
from app.llm.exceptions import (
    LLMConfigurationError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.llm.types import (
    LLMGenerationRequest,
    LLMGenerationResponse,
    LLMUsage,
)
from app.main import create_app
from app.models import (
    EMBEDDING_DIMENSION,
    Document,
    DocumentChunk,
    DocumentChunkPage,
    DocumentPage,
    DocumentStatus,
)
from app.rag.bm25_retriever import BM25Retriever
from app.rag.chunker import TokenAwareChunker
from app.rag.context_builder import ContextBuilder
from app.rag.embeddings import EmbeddingGenerationError
from app.rag.prompt_builder import GroundedPromptBuilder
from app.rag.reranker import CrossEncoderReranker
from app.rag.retrieval_types import PageProvenance, RankedChunk, RetrievedChunk
from app.services.answer_generation import AnswerGenerationService
from app.services.concurrency import DocumentLockManager
from app.services.document_indexing import DocumentIndexingService
from app.services.document_ingestion import DocumentIngestionService
from app.services.document_management import DocumentManagementService
from app.services.hybrid_retrieval import HybridRetrievalService
from app.services.pdf_extractor import PyMuPDFExtractor
from app.services.storage import PDFStorageService

_WORD_RE = re.compile(r"\S+")
_ALNUM_RE = re.compile(r"[a-z0-9]+")


class _OfflineTokenizer:
    def count_tokens(self, text: str) -> int:
        return len(_WORD_RE.findall(text))

    def split_by_tokens(
        self,
        text: str,
        max_tokens: int,
    ) -> list[tuple[str, int, int]]:
        matches = list(_WORD_RE.finditer(text))
        slices: list[tuple[str, int, int]] = []
        for idx in range(0, len(matches), max_tokens):
            window = matches[idx : idx + max_tokens]
            slices.append(
                (
                    text[window[0].start() : window[-1].end()],
                    window[0].start(),
                    window[-1].end(),
                )
            )
        return slices

    def tail_by_tokens(
        self,
        text: str,
        max_tokens: int,
    ) -> tuple[str, int, int] | None:
        matches = list(_WORD_RE.finditer(text))
        if not matches:
            return None
        window = matches[-max_tokens:]
        return (
            text[window[0].start() : window[-1].end()],
            window[0].start(),
            window[-1].end(),
        )


class _HashedEmbeddingProvider:
    """Deterministic 384-dim bag-of-words hashed L2-normalized embedding provider."""

    def __init__(self) -> None:
        self._model_name = "BAAI/bge-small-en-v1.5"
        self._dimension = EMBEDDING_DIMENSION
        self.error: Exception | None = None
        self.embed_call_count = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        self.embed_call_count += 1
        if self.error is not None:
            raise self.error
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dimension
            tokens = _ALNUM_RE.findall(text.lower())
            for token in tokens:
                bucket = sum(ord(ch) * (i + 1) for i, ch in enumerate(token)) % self._dimension
                vec[bucket] += 1.0
            norm = math.sqrt(sum(v * v for v in vec))
            if norm == 0.0:
                vec[0] = 1.0
                norm = 1.0
            vectors.append([v / norm for v in vec])
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


class _SQLiteCosineSemanticRetriever:
    """SQLite-compatible DB-backed semantic retriever mirroring SemanticRetriever filters."""

    def __init__(self, embedding_provider: _HashedEmbeddingProvider) -> None:
        self._provider = embedding_provider

    def search(
        self,
        session: Session,
        query: str,
        *,
        top_k: int,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> list[RankedChunk]:
        query_vec = self._provider.embed_query(query)
        stmt = (
            select(DocumentChunk, Document.original_filename)
            .join(Document, DocumentChunk.document_id == Document.id)
            .options(selectinload(DocumentChunk.page_spans))
            .where(
                Document.status == DocumentStatus.COMPLETED,
                DocumentChunk.embedding.is_not(None),
                DocumentChunk.embedding_model == self._provider.model_name,
            )
        )
        if document_ids is not None:
            stmt = stmt.where(DocumentChunk.document_id.in_(list(document_ids)))

        rows = session.execute(stmt).all()
        scored: list[tuple[float, str, DocumentChunk, str]] = []
        for chunk, filename in rows:
            raw_vec = [float(x) for x in chunk.embedding]  # type: ignore[union-attr]
            dot = sum(a * b for a, b in zip(query_vec, raw_vec, strict=True))
            sim = float(max(-1.0, min(1.0, dot)))
            scored.append((sim, str(chunk.id), chunk, filename))

        scored.sort(key=lambda item: (-item[0], item[1]))
        ranked: list[RankedChunk] = []
        for rank_idx, (sim, _cid, chunk, filename) in enumerate(scored[:top_k], start=1):
            spans = tuple(
                PageProvenance(
                    document_page_id=span.document_page_id,
                    page_number=span.page_number,
                    char_start=span.char_start,
                    char_end=span.char_end,
                )
                for span in sorted(chunk.page_spans, key=lambda s: (s.page_number, s.char_start))
            )
            ranked.append(
                RankedChunk(
                    chunk=RetrievedChunk(
                        chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        original_filename=filename,
                        chunk_index=chunk.chunk_index,
                        content=chunk.content,
                        token_count=chunk.token_count,
                        page_start=chunk.page_start,
                        page_end=chunk.page_end,
                        page_spans=spans,
                    ),
                    rank=rank_idx,
                    score=sim,
                    source="semantic",
                )
            )
        return ranked


class _LexicalFakeCrossEncoder:
    """Deterministic fake CrossEncoder scoring query-passage token overlap."""

    num_labels = 1

    def predict(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        batch_size: int = 16,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
    ) -> list[float]:
        scores: list[float] = []
        for query, passage in pairs:
            q_terms = set(_ALNUM_RE.findall(query.lower()))
            p_terms = set(_ALNUM_RE.findall(passage.lower()))
            overlap = len(q_terms & p_terms)
            scores.append(float(overlap) + 0.25)
        return scores


class _DynamicFakeLLMProvider:
    """Controllable offline LLMProvider inspecting real built prompts."""

    def __init__(self) -> None:
        self.calls: list[LLMGenerationRequest] = []
        self.handler: Callable[[LLMGenerationRequest], dict[str, Any]] | None = None
        self.error: Exception | None = None

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return "gemini-2.5-flash"

    def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        assert self.handler is not None
        payload = self.handler(request)
        return LLMGenerationResponse(
            text=json.dumps(payload),
            provider=self.provider_name,
            model=self.model_name,
            usage=LLMUsage(prompt_tokens=180, completion_tokens=55, total_tokens=235),
            finish_reason="STOP",
        )


def _build_pdf_bytes(pages: list[str | None]) -> bytes:
    pdf = pymupdf.open()
    try:
        for text in pages:
            page = pdf.new_page()
            if text:
                page.insert_text((72, 72), text)
        return pdf.tobytes()
    finally:
        pdf.close()


def _parse_first_source_from_prompt(user_prompt: str) -> dict[str, Any]:
    """Extract real S1 header metadata & first passage line from GroundedPrompt."""
    doc_match = re.search(r"=== SOURCE \[S1\] ===\nDocument Filename: .+\nDocument ID: ([0-9a-f-]+)\nChunk ID: ([0-9a-f-]+)\nPages: \d+-\d+ \(exact pages: ([0-9, ]+)\)\n--- BEGIN UNTRUSTED PASSAGE TEXT ---\n\| (.+)", user_prompt)
    assert doc_match is not None, f"Could not parse S1 header from prompt:\n{user_prompt}"
    pages = [int(p.strip()) for p in doc_match.group(3).split(",") if p.strip()]
    return {
        "document_id": doc_match.group(1),
        "chunk_id": doc_match.group(2),
        "page_numbers": pages,
        "first_line": doc_match.group(4).strip(),
    }


class _E2EHarness:
    def __init__(
        self,
        *,
        app: FastAPI,
        session_factory: sessionmaker[Session],
        upload_dir: Path,
        embedder: _HashedEmbeddingProvider,
        bm25: BM25Retriever,
        llm: _DynamicFakeLLMProvider,
    ) -> None:
        self.app = app
        self.session_factory = session_factory
        self.upload_dir = upload_dir
        self.embedder = embedder
        self.bm25 = bm25
        self.llm = llm


@pytest.fixture
def e2e(tmp_path: Path) -> Generator[_E2EHarness, None, None]:
    engine: Engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    metadata = get_metadata()
    metadata.create_all(engine)
    session_factory = sessionmaker(
        bind=engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )

    upload_dir = tmp_path / "data" / "uploads"
    storage = PDFStorageService(
        upload_dir=upload_dir,
        max_upload_size_bytes=25 * 1024 * 1024,
        chunk_size_bytes=64 * 1024,
        project_root=tmp_path,
    )
    embedder = _HashedEmbeddingProvider()
    bm25 = BM25Retriever()
    lock_manager = DocumentLockManager()
    reranker = CrossEncoderReranker(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        model_loader=lambda: _LexicalFakeCrossEncoder(),
    )
    llm = _DynamicFakeLLMProvider()

    ingestion_service = DocumentIngestionService(
        storage=storage,
        extractor=PyMuPDFExtractor(),
    )
    indexing_service = DocumentIndexingService(
        chunker=TokenAwareChunker(
            _OfflineTokenizer(),
            target_tokens=30,
            max_tokens=45,
            overlap_tokens=6,
        ),
        embedding_provider=embedder,
        lock_manager=lock_manager,
    )
    management_service = DocumentManagementService(
        storage=storage,
        bm25_retriever=bm25,
    )
    retrieval_service = HybridRetrievalService(
        semantic_retriever=_SQLiteCosineSemanticRetriever(embedder),
        bm25_retriever=bm25,
        reranker=reranker,
        rerank_enabled_by_default=False,
        rerank_candidate_limit=20,
        default_top_k=10,
        max_top_k=50,
    )
    answer_service = AnswerGenerationService(
        retrieval_service=retrieval_service,
        llm_provider=llm,
        context_builder=ContextBuilder(max_chunks=8, max_tokens=3000),
        prompt_builder=GroundedPromptBuilder(),
        default_top_k=8,
    )

    app = create_app()

    def override_get_db() -> Generator[Session, None, None]:
        with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_document_ingestion_service] = lambda: ingestion_service
    app.dependency_overrides[get_document_indexing_service] = lambda: indexing_service
    app.dependency_overrides[get_document_management_service] = lambda: management_service
    app.dependency_overrides[get_hybrid_retrieval_service] = lambda: retrieval_service
    app.dependency_overrides[get_answer_generation_service] = lambda: answer_service

    try:
        yield _E2EHarness(
            app=app,
            session_factory=session_factory,
            upload_dir=upload_dir,
            embedder=embedder,
            bm25=bm25,
            llm=llm,
        )
    finally:
        app.dependency_overrides.clear()
        metadata.drop_all(engine)
        engine.dispose()


# --- Workflow A: Upload -> Manual Indexing -> Document List & Detail ---


def test_e2e_upload_manual_index_list_and_detail(e2e: _E2EHarness) -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "FlashAttention computes exact attention using IO-aware SRAM tiling.",
            None,  # Blank page 2 must be stored as empty page but never cited in chunks
            "Experimental benchmarks demonstrate 3x wall-clock speedup on A100 GPUs.",
        ]
    )

    with TestClient(e2e.app) as client:
        # 1. Upload (default auto_index=false)
        upload_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("flash_attention.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload_resp.status_code == 201
        upload_body = upload_resp.json()
        doc_id = upload_body["id"]
        assert upload_body["original_filename"] == "flash_attention.pdf"
        assert upload_body["status"] == "completed"
        assert upload_body["page_count"] == 3
        assert upload_body["is_indexed"] is False
        assert upload_body["indexing_status"] == "skipped"
        assert upload_body["chunk_count"] == 0
        assert e2e.embedder.embed_call_count == 0

        # 2. Detail & list reflect unindexed state
        detail_before = client.get(f"/api/v1/documents/{doc_id}")
        assert detail_before.status_code == 200
        assert detail_before.json()["is_indexed"] is False
        assert detail_before.json()["chunk_count"] == 0

        # 3. Manual indexing
        index_resp = client.post(f"/api/v1/documents/{doc_id}/index")
        assert index_resp.status_code == 200
        index_body = index_resp.json()
        assert index_body["document_id"] == doc_id
        assert index_body["status"] == "indexed"
        assert index_body["chunk_count"] >= 1
        assert index_body["total_tokens"] > 0
        assert index_body["embedding_model"] == "BAAI/bge-small-en-v1.5"
        assert index_body["embedding_dimension"] == 384
        assert index_body["reindexed"] is False
        assert e2e.embedder.embed_call_count == 1

        # 4. Detail & list now reflect indexed state without leaking paths
        detail_after = client.get(f"/api/v1/documents/{doc_id}")
        assert detail_after.status_code == 200
        d_body = detail_after.json()
        assert d_body["is_indexed"] is True
        assert d_body["chunk_count"] == index_body["chunk_count"]
        assert d_body["total_tokens"] == index_body["total_tokens"]
        assert d_body["embedding_model"] == "BAAI/bge-small-en-v1.5"
        assert str(e2e.upload_dir) not in detail_after.text

        list_resp = client.get("/api/v1/documents")
        assert list_resp.status_code == 200
        list_body = list_resp.json()
        assert list_body["total"] == 1
        assert list_body["items"][0]["id"] == doc_id
        assert list_body["items"][0]["is_indexed"] is True


# --- Workflow B: Upload -> Automatic Indexing ---


def test_e2e_upload_auto_index_and_consistent_detail(e2e: _E2EHarness) -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "Low-Rank Adaptation freezes pretrained weights and injects trainable rank matrices.",
            "LoRA reduces trainable parameters by 10,000x on GPT-3 175B.",
        ]
    )

    with TestClient(e2e.app) as client:
        upload_resp = client.post(
            "/api/v1/documents/upload",
            params={"auto_index": "true"},
            files={"file": ("lora_paper.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload_resp.status_code == 201
        u_body = upload_resp.json()
        doc_id = u_body["id"]

        assert u_body["status"] == "completed"
        assert u_body["is_indexed"] is True
        assert u_body["indexing_status"] == "indexed"
        assert u_body["chunk_count"] >= 1
        assert u_body["total_tokens"] > 0
        assert u_body["embedding_model"] == "BAAI/bge-small-en-v1.5"
        assert u_body["indexing_error"] is None

        detail_resp = client.get(f"/api/v1/documents/{doc_id}")
        assert detail_resp.status_code == 200
        d_body = detail_resp.json()
        assert d_body["is_indexed"] == u_body["is_indexed"]
        assert d_body["chunk_count"] == u_body["chunk_count"]
        assert d_body["total_tokens"] == u_body["total_tokens"]
        assert d_body["embedding_model"] == u_body["embedding_model"]

        # Immediately searchable without calling POST /{id}/index
        search_resp = client.post(
            "/api/v1/retrieval/search",
            json={"query": "LoRA trainable parameters", "mode": "hybrid"},
        )
        assert search_resp.status_code == 200
        assert search_resp.json()["total_results"] >= 1
        assert search_resp.json()["results"][0]["document_id"] == doc_id


# --- Workflow C: Multi-Document Upload -> Retrieval Modes + Reranking + Provenance ---


def test_e2e_multi_document_retrieval_modes_reranking_and_provenance(
    e2e: _E2EHarness,
) -> None:
    pdf_a = _build_pdf_bytes(
        [
            "FlashAttention uses IO-aware SRAM block tiling to avoid HBM materialization.",
            None,  # Blank page 2
            "FlashAttention-2 achieves 2x speedup over FlashAttention on A100 GPUs.",
        ]
    )
    pdf_b = _build_pdf_bytes(
        [
            "LoRA decomposes weight updates into low-rank matrices A and B for fine-tuning.",
            "LoRA preserves inference latency with zero additional parameters at deployment.",
        ]
    )

    with TestClient(e2e.app) as client:
        doc_a_id = client.post(
            "/api/v1/documents/upload",
            params={"auto_index": "true"},
            files={"file": ("flash_attention.pdf", pdf_a, "application/pdf")},
        ).json()["id"]
        doc_b_id = client.post(
            "/api/v1/documents/upload",
            params={"auto_index": "true"},
            files={"file": ("lora_finetuning.pdf", pdf_b, "application/pdf")},
        ).json()["id"]

        # 1. BM25, semantic, and hybrid baseline retrieval
        for mode in ("bm25", "semantic", "hybrid"):
            resp = client.post(
                "/api/v1/retrieval/search",
                json={"query": "FlashAttention SRAM tiling speedup", "mode": mode, "top_k": 5},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["mode"] == mode
            assert body["reranked"] is False
            assert body["total_results"] >= 1
            top_hit = body["results"][0]
            assert top_hit["document_id"] == doc_a_id
            assert top_hit["original_filename"] == "flash_attention.pdf"
            assert len(top_hit["page_spans"]) >= 1
            cited_pages = {span["page_number"] for span in top_hit["page_spans"]}
            assert 2 not in cited_pages  # Blank page 2 never cited
            assert all(span["char_end"] > span["char_start"] for span in top_hit["page_spans"])

        # 2. Hybrid retrieval with cross-encoder reranking enabled
        rerank_resp = client.post(
            "/api/v1/retrieval/search",
            json={
                "query": "LoRA low-rank matrices fine-tuning",
                "mode": "hybrid",
                "top_k": 3,
                "rerank": True,
            },
        )
        assert rerank_resp.status_code == 200
        rr_body = rerank_resp.json()
        assert rr_body["reranked"] is True
        assert rr_body["rerank_model"] == "cross-encoder/ms-marco-MiniLM-L-6-v2"
        assert rr_body["results"][0]["document_id"] == doc_b_id
        assert rr_body["results"][0]["rerank_rank"] == 1
        assert rr_body["results"][0]["rerank_score"] is not None
        assert rr_body["results"][0]["rrf_score"] > 0

        # 3. Document-scoped retrieval restricts strictly to doc_b
        scoped_resp = client.post(
            "/api/v1/retrieval/search",
            json={
                "query": "FlashAttention LoRA",
                "mode": "hybrid",
                "document_ids": [doc_b_id],
            },
        )
        assert scoped_resp.status_code == 200
        assert all(hit["document_id"] == doc_b_id for hit in scoped_resp.json()["results"])


# --- Workflow D: Retrieval -> Grounded QA + Citation & Quote Integrity ---


def test_e2e_retrieval_to_grounded_qa_citations_quotes_and_fail_closed(
    e2e: _E2EHarness,
) -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "FlashAttention-2 achieves 2x speedup over FlashAttention on A100 GPUs.",
            "Using [CLS] and [SEP] tokens, attention memory scales linearly with sequence length.",
        ]
    )

    with TestClient(e2e.app) as client:
        doc_id = client.post(
            "/api/v1/documents/upload",
            params={"auto_index": "true"},
            files={"file": ("flash2.pdf", pdf_bytes, "application/pdf")},
        ).json()["id"]

        # D1: Valid grounded answer with verified inline [S1], scientific notation, verbatim quote, and rerank=true
        def valid_llm_handler(req: LLMGenerationRequest) -> dict[str, Any]:
            s1 = _parse_first_source_from_prompt(req.user_prompt)
            return {
                "status": "answered",
                "answer": (
                    "With [CLS] and [SEP] notation in [0, 1] (cf. [Table S1]), "
                    "FlashAttention-2 achieves a 2x speedup on A100 GPUs [S1]."
                ),
                "citations": [
                    {
                        "source_id": "S1",
                        "document_id": s1["document_id"],
                        "chunk_id": s1["chunk_id"],
                        "page_numbers": s1["page_numbers"],
                        "quote": "2x speedup over FlashAttention",
                    }
                ],
            }

        e2e.llm.handler = valid_llm_handler
        qa_ok = client.post(
            "/api/v1/qa/ask",
            json={
                "question": "What speedup does FlashAttention-2 achieve?",
                "document_ids": [doc_id],
                "mode": "hybrid",
                "rerank": True,
                "include_retrieved_chunks": True,
            },
        )
        assert qa_ok.status_code == 200
        ok_body = qa_ok.json()
        assert ok_body["status"] == "answered"
        assert ok_body["reranked"] is True
        assert ok_body["llm_provider"] == "gemini"
        assert ok_body["usage"]["total_tokens"] == 235
        assert len(ok_body["citations"]) == 1
        cit = ok_body["citations"][0]
        assert cit["source_label"] == "S1"
        assert cit["document_id"] == doc_id
        assert cit["original_filename"] == "flash2.pdf"
        assert cit["quote"] == "2x speedup over FlashAttention"
        assert len(cit["page_spans"]) >= 1
        assert ok_body["retrieved_chunks"] is not None
        assert len(ok_body["retrieved_chunks"]) >= 1

        # D2: Fabricated inline citation [S99] fails closed even when structured S1 is valid
        def fabricated_inline_handler(req: LLMGenerationRequest) -> dict[str, Any]:
            s1 = _parse_first_source_from_prompt(req.user_prompt)
            return {
                "status": "answered",
                "answer": "FlashAttention-2 is 2x faster [S1] and 100x faster on TPUs [S99].",
                "citations": [
                    {
                        "source_id": "S1",
                        "document_id": s1["document_id"],
                        "chunk_id": s1["chunk_id"],
                        "page_numbers": s1["page_numbers"],
                    }
                ],
            }

        e2e.llm.handler = fabricated_inline_handler
        qa_fab = client.post(
            "/api/v1/qa/ask",
            json={"question": "Compare GPU and TPU speedups.", "document_ids": [doc_id]},
        )
        assert qa_fab.status_code == 200
        assert qa_fab.json()["status"] == "insufficient_evidence"
        assert qa_fab.json()["citations"] == []
        assert "[S99]" not in qa_fab.json()["answer"]

        # D3: Fabricated/paraphrased quote is stripped to None while verified citation survives
        def fabricated_quote_handler(req: LLMGenerationRequest) -> dict[str, Any]:
            s1 = _parse_first_source_from_prompt(req.user_prompt)
            return {
                "status": "answered",
                "answer": "FlashAttention-2 reports a 2x speedup [S1].",
                "citations": [
                    {
                        "source_id": "S1",
                        "document_id": s1["document_id"],
                        "chunk_id": s1["chunk_id"],
                        "page_numbers": s1["page_numbers"],
                        "quote": "This completely fabricated quote is not in the PDF.",
                    }
                ],
            }

        e2e.llm.handler = fabricated_quote_handler
        qa_quote = client.post(
            "/api/v1/qa/ask",
            json={"question": "What speedup is reported?", "document_ids": [doc_id]},
        )
        assert qa_quote.status_code == 200
        q_body = qa_quote.json()
        assert q_body["status"] == "answered"
        assert len(q_body["citations"]) == 1
        assert q_body["citations"][0]["document_id"] == doc_id
        assert q_body["citations"][0]["quote"] is None


# --- Workflow E: Document Deletion -> Cascade, PDF Cleanup, Retrieval & QA Exclusion ---


def test_e2e_document_deletion_cascades_cleans_pdf_and_clears_retrieval_and_qa(
    e2e: _E2EHarness,
) -> None:
    pdf_del = _build_pdf_bytes(["Quantum error correction with surface codes achieves threshold."])
    pdf_keep = _build_pdf_bytes(["Transformer distillation compresses BERT into DistilBERT."])

    with TestClient(e2e.app) as client:
        del_id = client.post(
            "/api/v1/documents/upload",
            params={"auto_index": "true"},
            files={"file": ("surface_codes.pdf", pdf_del, "application/pdf")},
        ).json()["id"]
        keep_id = client.post(
            "/api/v1/documents/upload",
            params={"auto_index": "true"},
            files={"file": ("distilbert.pdf", pdf_keep, "application/pdf")},
        ).json()["id"]

        # Confirm both PDFs exist on disk and del_id is searchable
        assert len(list(e2e.upload_dir.glob("*.pdf"))) == 2
        pre_search = client.post(
            "/api/v1/retrieval/search",
            json={"query": "surface codes quantum threshold", "mode": "hybrid"},
        )
        assert pre_search.status_code == 200
        assert any(hit["document_id"] == del_id for hit in pre_search.json()["results"])

        # Delete del_id
        del_resp = client.delete(f"/api/v1/documents/{del_id}")
        assert del_resp.status_code == 200
        assert del_resp.json() == {
            "document_id": del_id,
            "original_filename": "surface_codes.pdf",
            "status": "deleted",
        }

        # Physical PDF removed (only keep_id's PDF remains)
        assert len(list(e2e.upload_dir.glob("*.pdf"))) == 1
        assert client.get(f"/api/v1/documents/{del_id}").status_code == 404
        assert client.get(f"/api/v1/documents/{keep_id}").status_code == 200

        # Verify DB cascade removed Document, DocumentPage, DocumentChunk, DocumentChunkPage
        del_uuid = uuid.UUID(del_id)
        keep_uuid = uuid.UUID(keep_id)
        with e2e.session_factory() as session:
            assert session.get(Document, del_uuid) is None
            assert (
                session.scalars(
                    select(DocumentPage).where(DocumentPage.document_id == del_uuid)
                ).all()
                == []
            )
            assert (
                session.scalars(
                    select(DocumentChunk).where(DocumentChunk.document_id == del_uuid)
                ).all()
                == []
            )
            keep_chunks = session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == keep_uuid)
            ).all()
            assert len(keep_chunks) >= 1
            remaining_spans = session.scalars(select(DocumentChunkPage)).all()
            keep_chunk_ids = {c.id for c in keep_chunks}
            assert len(remaining_spans) >= 1
            assert all(span.chunk_id in keep_chunk_ids for span in remaining_spans)

        # Retrieval across all modes returns zero hits for deleted document
        for mode in ("hybrid", "bm25", "semantic"):
            post_search = client.post(
                "/api/v1/retrieval/search",
                json={"query": "surface codes quantum threshold", "mode": mode},
            )
            assert post_search.status_code == 200
            assert all(hit["document_id"] != del_id for hit in post_search.json()["results"])

        # QA scoped to deleted document short-circuits without invoking LLM
        e2e.llm.error = AssertionError("LLM must not be called when retrieval is empty")
        qa_after_del = client.post(
            "/api/v1/qa/ask",
            json={"question": "What threshold did surface codes reach?", "document_ids": [del_id]},
        )
        assert qa_after_del.status_code == 200
        assert qa_after_del.json()["status"] == "insufficient_evidence"
        assert qa_after_del.json()["citations"] == []
        assert e2e.llm.calls == []


# --- Workflow F: End-to-End Failure Scenarios ---


def test_e2e_failure_scenarios_across_upload_index_management_retrieval_and_qa(
    e2e: _E2EHarness,
) -> None:
    valid_pdf = _build_pdf_bytes(["Graph neural networks propagate node representations."])
    missing_id = str(uuid.uuid4())

    with TestClient(e2e.app) as client:
        # 1. Invalid PDF upload -> 400 and zero persisted files/rows
        bad_upload = client.post(
            "/api/v1/documents/upload",
            files={"file": ("spoof.pdf", b"not a valid pdf header", "application/pdf")},
        )
        assert bad_upload.status_code == 400
        assert bad_upload.json()["error_code"] == "invalid_document"
        assert list(e2e.upload_dir.glob("*")) == []

        # 2. Automatic indexing failure after successful upload -> 201 partial success,
        #    preserves PDF & DB rows, and allows manual retry
        e2e.embedder.error = EmbeddingGenerationError("internal-embed-secret-xyz")
        auto_fail = client.post(
            "/api/v1/documents/upload",
            params={"auto_index": "true"},
            files={"file": ("gnn_paper.pdf", valid_pdf, "application/pdf")},
        )
        assert auto_fail.status_code == 201
        af_body = auto_fail.json()
        doc_id = af_body["id"]
        assert af_body["status"] == "completed"
        assert af_body["is_indexed"] is False
        assert af_body["indexing_status"] == "failed"
        assert "internal-embed-secret-xyz" not in auto_fail.text
        assert len(list(e2e.upload_dir.glob("*.pdf"))) == 1

        # 3. Duplicate upload -> 409 referencing existing document_id
        dup_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("gnn_copy.pdf", valid_pdf, "application/pdf")},
        )
        assert dup_resp.status_code == 409
        assert dup_resp.json()["error_code"] == "duplicate_document"
        assert dup_resp.json()["document_id"] == doc_id
        assert len(list(e2e.upload_dir.glob("*.pdf"))) == 1

        # 4. Manual indexing failure -> sanitized 500
        idx_fail = client.post(f"/api/v1/documents/{doc_id}/index")
        assert idx_fail.status_code == 500
        assert idx_fail.json()["error_code"] == "indexing_failed"
        assert "internal-embed-secret-xyz" not in idx_fail.text

        # Clear embedder failure before verifying retrieval on unavailable/unindexed documents
        e2e.embedder.error = None

        # 5. Missing document detail & deletion -> 404
        assert client.get(f"/api/v1/documents/{missing_id}").status_code == 404
        assert client.delete(f"/api/v1/documents/{missing_id}").status_code == 404

        # 6. Retrieval & QA for unavailable / unindexed documents -> clean empty 200
        empty_missing = client.post(
            "/api/v1/retrieval/search",
            json={"query": "graph neural networks", "document_ids": [missing_id]},
        )
        assert empty_missing.status_code == 200
        assert empty_missing.json()["total_results"] == 0
        assert empty_missing.json()["results"] == []

        empty_unindexed = client.post(
            "/api/v1/retrieval/search",
            json={"query": "graph neural networks", "document_ids": [doc_id]},
        )
        assert empty_unindexed.status_code == 200
        assert empty_unindexed.json()["total_results"] == 0

        qa_unindexed = client.post(
            "/api/v1/qa/ask",
            json={"question": "What do graph neural networks do?", "document_ids": [doc_id]},
        )
        assert qa_unindexed.status_code == 200
        assert qa_unindexed.json()["status"] == "insufficient_evidence"
        assert qa_unindexed.json()["citations"] == []

        # Manual retry indexing succeeds cleanly after embedder recovery
        retry_ok = client.post(f"/api/v1/documents/{doc_id}/index")
        assert retry_ok.status_code == 200
        assert retry_ok.json()["status"] == "indexed"

        # 7. QA upstream provider failures -> sanitized HTTP 504 / 429 / 503
        for llm_err, expected_status, expected_code in (
            (LLMTimeoutError("timeout secret-key-123"), 504, "llm_timeout"),
            (LLMRateLimitError("429 secret-key-123"), 429, "llm_rate_limited"),
            (LLMConfigurationError("missing secret-key-123"), 503, "llm_not_configured"),
        ):
            e2e.llm.error = llm_err
            qa_err = client.post(
                "/api/v1/qa/ask",
                json={"question": "What do graph neural networks do?", "document_ids": [doc_id]},
            )
            assert qa_err.status_code == expected_status
            assert qa_err.json()["error_code"] == expected_code
            assert "secret-key-123" not in qa_err.text
