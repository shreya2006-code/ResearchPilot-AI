"""create_document_chunks_and_page_provenance

Revision ID: e3c3876ecf0d
Revises: 6b619ba8eb64
Create Date: 2026-12-29 17:37:25.613499+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import pgvector.sqlalchemy
import sqlalchemy as sa
from alembic import op


# Revision identifiers, used by Alembic.
revision: str = "e3c3876ecf0d"
down_revision: str | Sequence[str] | None = "6b619ba8eb64"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply additive schema upgrade for document chunks, provenance, and embeddings."""
    # Ensure pgvector extension is available without failing if already enabled.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "document_chunks",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("char_count", sa.Integer(), nullable=False),
        sa.Column("page_start", sa.Integer(), nullable=False),
        sa.Column("page_end", sa.Integer(), nullable=False),
        sa.Column("embedding", pgvector.sqlalchemy.Vector(384), nullable=True),
        sa.Column("embedding_model", sa.String(length=128), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "chunk_index >= 0",
            name=op.f("ck_document_chunks_chunk_index_non_negative"),
        ),
        sa.CheckConstraint(
            "token_count > 0",
            name=op.f("ck_document_chunks_token_count_positive"),
        ),
        sa.CheckConstraint(
            "char_count > 0",
            name=op.f("ck_document_chunks_char_count_positive"),
        ),
        sa.CheckConstraint(
            "page_start >= 1",
            name=op.f("ck_document_chunks_page_start_positive"),
        ),
        sa.CheckConstraint(
            "page_end >= page_start",
            name=op.f("ck_document_chunks_page_end_gte_page_start"),
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name=op.f("fk_document_chunks_document_id_documents"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_document_chunks")),
        sa.UniqueConstraint(
            "document_id",
            "chunk_index",
            name="uq_document_chunks_document_id_chunk_index",
        ),
    )
    op.create_index(
        "ix_document_chunks_document_id_page_start",
        "document_chunks",
        ["document_id", "page_start"],
        unique=False,
    )
    op.create_index(
        "ix_document_chunks_embedding_hnsw",
        "document_chunks",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
        postgresql_where=sa.text("embedding IS NOT NULL"),
    )

    op.create_table(
        "document_chunk_pages",
        sa.Column("chunk_id", sa.Uuid(), nullable=False),
        sa.Column("document_page_id", sa.Uuid(), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=False),
        sa.Column("char_start", sa.Integer(), nullable=False),
        sa.Column("char_end", sa.Integer(), nullable=False),
        sa.CheckConstraint(
            "page_number >= 1",
            name=op.f("ck_document_chunk_pages_page_number_positive"),
        ),
        sa.CheckConstraint(
            "char_start >= 0",
            name=op.f("ck_document_chunk_pages_char_start_non_negative"),
        ),
        sa.CheckConstraint(
            "char_end > char_start",
            name=op.f("ck_document_chunk_pages_char_end_gt_char_start"),
        ),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["document_chunks.id"],
            name=op.f("fk_document_chunk_pages_chunk_id_document_chunks"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["document_page_id"],
            ["document_pages.id"],
            name=op.f("fk_document_chunk_pages_document_page_id_document_pages"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "chunk_id",
            "document_page_id",
            name=op.f("pk_document_chunk_pages"),
        ),
    )
    op.create_index(
        "ix_document_chunk_pages_document_page_id",
        "document_chunk_pages",
        ["document_page_id"],
        unique=False,
    )
    op.create_index(
        "ix_document_chunk_pages_page_number",
        "document_chunk_pages",
        ["page_number"],
        unique=False,
    )


def downgrade() -> None:
    """Revert only the new chunk and provenance tables/indexes (keeps vector extension)."""
    op.drop_index("ix_document_chunk_pages_page_number", table_name="document_chunk_pages")
    op.drop_index("ix_document_chunk_pages_document_page_id", table_name="document_chunk_pages")
    op.drop_table("document_chunk_pages")

    op.drop_index("ix_document_chunks_embedding_hnsw", table_name="document_chunks")
    op.drop_index("ix_document_chunks_document_id_page_start", table_name="document_chunks")
    op.drop_table("document_chunks")
