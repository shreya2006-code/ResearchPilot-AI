"""Transactional document chunking and pgvector embedding indexing service."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from sqlalchemy import delete, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models import (
    Document,
    DocumentChunk,
    DocumentChunkPage,
    DocumentPage,
    DocumentStatus,
)
from app.rag.chunker import PageTextInput, TokenAwareChunker
from app.rag.embeddings import (
    EmbeddingGenerationError,
    EmbeddingProvider,
    validate_embedding_vectors,
)
from app.services.exceptions import (
    DocumentIndexingError,
    DocumentNotFoundError,
    DocumentNotReadyError,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DocumentIndexingResult:
    """Summary of a completed document chunking and embedding indexing operation."""

    document_id: uuid.UUID
    chunk_count: int
    total_tokens: int
    embedding_model: str
    embedding_dimension: int
    reindexed: bool


class DocumentIndexingService:
    """Chunks extracted document pages, generates embeddings, and stores them atomically."""

    def __init__(
        self,
        *,
        chunker: TokenAwareChunker,
        embedding_provider: EmbeddingProvider,
    ) -> None:
        self._chunker = chunker
        self._embedding_provider = embedding_provider

    def index_document(
        self,
        session: Session,
        document_id: uuid.UUID,
        *,
        force_reindex: bool = False,
    ) -> DocumentIndexingResult:
        """Index a completed document into ``document_chunks`` and ``document_chunk_pages``.

        - Idempotent by default: if chunks already exist and ``force_reindex`` is False,
          returns the existing index summary without recomputing embeddings.
        - Transactional and rollback-safe: embeddings are generated before modifying the
          database, and deleting prior chunks + inserting new chunks happens inside a
          single database transaction.
        """
        document = session.get(Document, document_id)
        if document is None:
            raise DocumentNotFoundError(document_id)

        if document.status is not DocumentStatus.COMPLETED:
            raise DocumentNotReadyError(
                document_id,
                f"Document must have status 'completed' before indexing (current status: '{document.status.value}').",
            )

        existing_summary = self._get_existing_index_summary(session, document_id)
        if existing_summary is not None and not force_reindex:
            existing_count, existing_tokens, existing_model = existing_summary
            return DocumentIndexingResult(
                document_id=document_id,
                chunk_count=existing_count,
                total_tokens=existing_tokens,
                embedding_model=existing_model or self._embedding_provider.model_name,
                embedding_dimension=self._embedding_provider.dimension,
                reindexed=False,
            )

        pages = session.scalars(
            select(DocumentPage)
            .where(DocumentPage.document_id == document_id)
            .order_by(DocumentPage.page_number.asc())
        ).all()
        if not pages:
            raise DocumentNotReadyError(
                document_id,
                "Document has no extracted pages available for indexing.",
            )

        page_inputs = [
            PageTextInput(
                document_page_id=page.id,
                page_number=page.page_number,
                text=page.extracted_text,
            )
            for page in pages
        ]
        text_chunks = self._chunker.chunk_pages(page_inputs)
        if not text_chunks:
            raise DocumentNotReadyError(
                document_id,
                "Document pages contain no indexable text.",
            )

        # Generate and validate all embeddings BEFORE mutating existing DB rows
        # so inference errors leave prior state completely untouched.
        try:
            raw_vectors = self._embedding_provider.embed_texts(
                [chunk.content for chunk in text_chunks]
            )
            vectors = validate_embedding_vectors(
                raw_vectors,
                expected_count=len(text_chunks),
                expected_dimension=self._embedding_provider.dimension,
            )
        except EmbeddingGenerationError as exc:
            logger.error(
                "Embedding generation failed during indexing (%s).",
                type(exc).__name__,
            )
            raise DocumentIndexingError(
                "Failed to generate embeddings for document chunks."
            ) from exc

        chunk_models: list[DocumentChunk] = []
        for chunk, vector in zip(text_chunks, vectors, strict=True):
            chunk_model = DocumentChunk(
                document_id=document_id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                token_count=chunk.token_count,
                char_count=chunk.char_count,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                embedding=vector,
                embedding_model=self._embedding_provider.model_name,
            )
            chunk_model.page_spans = [
                DocumentChunkPage(
                    document_page_id=span.document_page_id,
                    page_number=span.page_number,
                    char_start=span.char_start,
                    char_end=span.char_end,
                )
                for span in chunk.page_spans
            ]
            chunk_models.append(chunk_model)

        reindexed = existing_summary is not None
        try:
            if reindexed:
                session.execute(
                    delete(DocumentChunk).where(
                        DocumentChunk.document_id == document_id
                    )
                )
                session.flush()
            session.add_all(chunk_models)
            session.commit()
        except SQLAlchemyError as exc:
            session.rollback()
            logger.error(
                "Database persistence failed during indexing (%s).",
                type(exc).__name__,
            )
            raise DocumentIndexingError(
                "Failed to persist indexed document chunks."
            ) from exc

        return DocumentIndexingResult(
            document_id=document_id,
            chunk_count=len(chunk_models),
            total_tokens=sum(chunk.token_count for chunk in text_chunks),
            embedding_model=self._embedding_provider.model_name,
            embedding_dimension=self._embedding_provider.dimension,
            reindexed=reindexed,
        )

    @staticmethod
    def _get_existing_index_summary(
        session: Session,
        document_id: uuid.UUID,
    ) -> tuple[int, int, str | None] | None:
        row = session.execute(
            select(
                func.count(DocumentChunk.id),
                func.coalesce(func.sum(DocumentChunk.token_count), 0),
                func.max(DocumentChunk.embedding_model),
            ).where(DocumentChunk.document_id == document_id)
        ).one()
        count = int(row[0] or 0)
        if count == 0:
            return None
        return count, int(row[1] or 0), row[2]
