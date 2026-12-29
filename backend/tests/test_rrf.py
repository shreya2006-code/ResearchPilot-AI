"""Comprehensive unit tests for Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import math
import uuid

import pytest

from app.rag import (
    DEFAULT_RRF_K,
    PageProvenance,
    RankedChunk,
    RetrievedChunk,
    reciprocal_rank_fusion,
)


def _make_chunk(
    *,
    chunk_id: uuid.UUID | None = None,
    document_id: uuid.UUID | None = None,
    filename: str = "paper.pdf",
    chunk_index: int = 0,
    page_start: int = 1,
    page_end: int = 1,
) -> RetrievedChunk:
    cid = chunk_id or uuid.uuid4()
    did = document_id or uuid.uuid4()
    spans = tuple(
        PageProvenance(
            document_page_id=uuid.uuid4(),
            page_number=page_num,
            char_start=0,
            char_end=25,
        )
        for page_num in range(page_start, page_end + 1)
    )
    return RetrievedChunk(
        chunk_id=cid,
        document_id=did,
        original_filename=filename,
        chunk_index=chunk_index,
        content=f"Chunk {chunk_index} text from {filename}",
        token_count=10,
        page_start=page_start,
        page_end=page_end,
        page_spans=spans,
    )


def test_rrf_both_empty_returns_empty_list() -> None:
    assert reciprocal_rank_fusion([], []) == []


def test_rrf_semantic_only_preserves_provenance_and_formula() -> None:
    chunk_a = _make_chunk(filename="attention.pdf", page_start=2, page_end=3)
    chunk_b = _make_chunk(filename="attention.pdf", chunk_index=1, page_start=4, page_end=4)

    semantic = [
        RankedChunk(chunk=chunk_a, rank=1, score=0.92, source="semantic"),
        RankedChunk(chunk=chunk_b, rank=2, score=0.81, source="semantic"),
    ]

    hits = reciprocal_rank_fusion(semantic, [], k=60)

    assert len(hits) == 2
    assert hits[0].rank == 1
    assert hits[0].chunk == chunk_a
    assert hits[0].chunk.page_spans == chunk_a.page_spans
    assert hits[0].semantic_rank == 1
    assert hits[0].semantic_score == 0.92
    assert hits[0].bm25_rank is None
    assert hits[0].bm25_score is None
    assert math.isclose(hits[0].rrf_score, 1.0 / 61, rel_tol=1e-12)

    assert hits[1].rank == 2
    assert hits[1].chunk == chunk_b
    assert math.isclose(hits[1].rrf_score, 1.0 / 62, rel_tol=1e-12)


def test_rrf_bm25_only_preserves_provenance_and_formula() -> None:
    chunk_a = _make_chunk(filename="bm25_paper.pdf", page_start=5, page_end=5)
    bm25 = [RankedChunk(chunk=chunk_a, rank=1, score=14.7, source="bm25")]

    hits = reciprocal_rank_fusion([], bm25, k=DEFAULT_RRF_K)

    assert len(hits) == 1
    assert hits[0].rank == 1
    assert hits[0].chunk == chunk_a
    assert hits[0].semantic_rank is None
    assert hits[0].semantic_score is None
    assert hits[0].bm25_rank == 1
    assert hits[0].bm25_score == 14.7
    assert math.isclose(hits[0].rrf_score, 1.0 / 61, rel_tol=1e-12)


def test_rrf_overlapping_chunks_are_deduplicated_and_boosted() -> None:
    chunk_sem_top = _make_chunk(filename="doc1.pdf", chunk_index=0)
    chunk_shared = _make_chunk(filename="doc2.pdf", chunk_index=1, page_start=3, page_end=4)
    chunk_bm25_top = _make_chunk(filename="doc3.pdf", chunk_index=2)

    semantic = [
        RankedChunk(chunk=chunk_sem_top, rank=1, score=0.95, source="semantic"),
        RankedChunk(chunk=chunk_shared, rank=2, score=0.88, source="semantic"),
    ]
    bm25 = [
        RankedChunk(chunk=chunk_bm25_top, rank=1, score=18.2, source="bm25"),
        RankedChunk(chunk=chunk_shared, rank=2, score=12.4, source="bm25"),
    ]

    hits = reciprocal_rank_fusion(semantic, bm25, k=60)

    assert len(hits) == 3
    # Shared chunk gets 1/62 + 1/62 = 2/62 (~0.032258), beating single-source rank 1 (1/61 ~0.016393)
    assert hits[0].chunk.chunk_id == chunk_shared.chunk_id
    assert hits[0].rank == 1
    assert hits[0].semantic_rank == 2
    assert hits[0].semantic_score == 0.88
    assert hits[0].bm25_rank == 2
    assert hits[0].bm25_score == 12.4
    assert math.isclose(hits[0].rrf_score, (1.0 / 62) + (1.0 / 62), rel_tol=1e-12)
    assert [hit.rank for hit in hits] == [1, 2, 3]


def test_rrf_disjoint_results_and_unequal_weights() -> None:
    chunk_sem = _make_chunk(filename="sem.pdf")
    chunk_bm25 = _make_chunk(filename="bm25.pdf")

    semantic = [RankedChunk(chunk=chunk_sem, rank=1, score=0.9, source="semantic")]
    bm25 = [RankedChunk(chunk=chunk_bm25, rank=1, score=10.0, source="bm25")]

    # Favor BM25 weight -> bm25 chunk must rank #1
    hits_bm25_favored = reciprocal_rank_fusion(
        semantic,
        bm25,
        k=60,
        semantic_weight=0.5,
        bm25_weight=2.0,
    )
    assert [h.chunk.chunk_id for h in hits_bm25_favored] == [
        chunk_bm25.chunk_id,
        chunk_sem.chunk_id,
    ]
    assert math.isclose(hits_bm25_favored[0].rrf_score, 2.0 / 61, rel_tol=1e-12)
    assert math.isclose(hits_bm25_favored[1].rrf_score, 0.5 / 61, rel_tol=1e-12)

    # Zero BM25 weight -> semantic chunk wins cleanly while bm25 hit retains rrf_score=0.0
    hits_zero_bm25 = reciprocal_rank_fusion(
        semantic,
        bm25,
        k=60,
        semantic_weight=1.0,
        bm25_weight=0.0,
    )
    assert hits_zero_bm25[0].chunk.chunk_id == chunk_sem.chunk_id
    assert hits_zero_bm25[1].rrf_score == 0.0


def test_rrf_deterministic_tie_breaking_across_input_orders() -> None:
    id_low = uuid.UUID("00000000-0000-0000-0000-000000000001")
    id_high = uuid.UUID("00000000-0000-0000-0000-000000000002")
    chunk_low = _make_chunk(chunk_id=id_low)
    chunk_high = _make_chunk(chunk_id=id_high)

    # Exact symmetric tie: same RRF score (1/61 + 1/62), same min_rank (1),
    # both dual-source, same semantic_score (0.85), same bm25_score (10.0) -> broken by chunk_id
    sem_order_1 = [
        RankedChunk(chunk=chunk_high, rank=1, score=0.85, source="semantic"),
        RankedChunk(chunk=chunk_low, rank=2, score=0.85, source="semantic"),
    ]
    bm25_order_1 = [
        RankedChunk(chunk=chunk_low, rank=1, score=10.0, source="bm25"),
        RankedChunk(chunk=chunk_high, rank=2, score=10.0, source="bm25"),
    ]

    # Reversed input listing order
    sem_order_2 = list(reversed(sem_order_1))
    bm25_order_2 = list(reversed(bm25_order_1))

    hits_1 = reciprocal_rank_fusion(sem_order_1, bm25_order_1, k=60)
    hits_2 = reciprocal_rank_fusion(sem_order_2, bm25_order_2, k=60)

    assert [h.chunk.chunk_id for h in hits_1] == [id_low, id_high]
    assert hits_1 == hits_2


def test_rrf_tie_breaker_prefers_higher_semantic_score_when_rrf_and_ranks_tie() -> None:
    id_a = uuid.UUID("00000000-0000-0000-0000-00000000000a")
    id_b = uuid.UUID("00000000-0000-0000-0000-00000000000b")
    chunk_a = _make_chunk(chunk_id=id_a)
    chunk_b = _make_chunk(chunk_id=id_b)

    semantic = [
        RankedChunk(chunk=chunk_a, rank=1, score=0.70, source="semantic"),
        RankedChunk(chunk=chunk_b, rank=2, score=0.95, source="semantic"),
    ]
    bm25 = [
        RankedChunk(chunk=chunk_b, rank=1, score=5.0, source="bm25"),
        RankedChunk(chunk=chunk_a, rank=2, score=5.0, source="bm25"),
    ]

    hits = reciprocal_rank_fusion(semantic, bm25, k=60)
    assert [h.chunk.chunk_id for h in hits] == [id_b, id_a]


def test_rrf_handles_duplicate_chunk_ids_within_single_list_without_double_counting() -> None:
    chunk_dup = _make_chunk(filename="dup.pdf")
    chunk_other = _make_chunk(filename="other.pdf")

    # Duplicate chunk_dup appears at rank 5 first and rank 1 second in semantic list.
    # Best rank (1, score 0.91) must be kept and NOT double-counted.
    semantic = [
        RankedChunk(chunk=chunk_dup, rank=5, score=0.50, source="semantic"),
        RankedChunk(chunk=chunk_other, rank=2, score=0.80, source="semantic"),
        RankedChunk(chunk=chunk_dup, rank=1, score=0.91, source="semantic"),
    ]

    hits = reciprocal_rank_fusion(semantic, [], k=60)

    assert len(hits) == 2
    assert hits[0].chunk.chunk_id == chunk_dup.chunk_id
    assert hits[0].semantic_rank == 1
    assert hits[0].semantic_score == 0.91
    assert math.isclose(hits[0].rrf_score, 1.0 / 61, rel_tol=1e-12)


def test_rrf_does_not_mutate_input_lists_and_respects_top_k() -> None:
    chunks = [_make_chunk(chunk_index=i) for i in range(4)]
    semantic = [
        RankedChunk(chunk=chunks[0], rank=1, score=0.9, source="semantic"),
        RankedChunk(chunk=chunks[1], rank=2, score=0.8, source="semantic"),
    ]
    bm25 = [
        RankedChunk(chunk=chunks[2], rank=1, score=9.0, source="bm25"),
        RankedChunk(chunk=chunks[3], rank=2, score=8.0, source="bm25"),
    ]
    semantic_snapshot = list(semantic)
    bm25_snapshot = list(bm25)

    hits = reciprocal_rank_fusion(semantic, bm25, k=60, top_k=2)

    assert len(hits) == 2
    assert [h.rank for h in hits] == [1, 2]
    assert semantic == semantic_snapshot
    assert bm25 == bm25_snapshot


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"k": 0},
        {"k": -5},
        {"k": True},
        {"semantic_weight": -0.1},
        {"semantic_weight": float("nan")},
        {"semantic_weight": float("inf")},
        {"bm25_weight": -1.0},
        {"bm25_weight": float("nan")},
        {"bm25_weight": False},
        {"top_k": 0},
        {"top_k": -1},
        {"top_k": True},
    ],
)
def test_rrf_parameter_validation(bad_kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], [], **bad_kwargs)  # type: ignore[arg-type]


def test_rrf_rejects_mismatched_source_in_input_lists() -> None:
    chunk = _make_chunk()
    wrong_for_semantic = [RankedChunk(chunk=chunk, rank=1, score=1.0, source="bm25")]
    wrong_for_bm25 = [RankedChunk(chunk=chunk, rank=1, score=1.0, source="semantic")]

    with pytest.raises(ValueError, match="source='semantic'"):
        reciprocal_rank_fusion(wrong_for_semantic, [])

    with pytest.raises(ValueError, match="source='bm25'"):
        reciprocal_rank_fusion([], wrong_for_bm25)


def test_rrf_rejects_both_weights_zero() -> None:
    with pytest.raises(ValueError, match="At least one of semantic_weight or bm25_weight"):
        reciprocal_rank_fusion([], [], semantic_weight=0.0, bm25_weight=0.0)


def test_rrf_rejects_duplicate_chunk_id_with_conflicting_content_in_semantic_list() -> None:
    shared_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    span = PageProvenance(uuid.uuid4(), page_number=1, char_start=0, char_end=15)

    chunk_v1 = RetrievedChunk(
        chunk_id=shared_id,
        document_id=doc_id,
        original_filename="paper.pdf",
        chunk_index=0,
        content="Original text version",
        token_count=3,
        page_start=1,
        page_end=1,
        page_spans=(span,),
    )
    chunk_v2 = RetrievedChunk(
        chunk_id=shared_id,
        document_id=doc_id,
        original_filename="paper.pdf",
        chunk_index=0,
        content="Conflicting text version",
        token_count=3,
        page_start=1,
        page_end=1,
        page_spans=(span,),
    )

    semantic = [
        RankedChunk(chunk=chunk_v1, rank=1, score=0.9, source="semantic"),
        RankedChunk(chunk=chunk_v2, rank=2, score=0.8, source="semantic"),
    ]

    with pytest.raises(ValueError, match="Conflicting RetrievedChunk metadata.*semantic"):
        reciprocal_rank_fusion(semantic, [])


def test_rrf_rejects_duplicate_chunk_id_with_conflicting_provenance_in_bm25_list() -> None:
    shared_id = uuid.uuid4()
    doc_id = uuid.uuid4()

    chunk_p1 = RetrievedChunk(
        chunk_id=shared_id,
        document_id=doc_id,
        original_filename="paper.pdf",
        chunk_index=0,
        content="Identical text content",
        token_count=3,
        page_start=1,
        page_end=1,
        page_spans=(PageProvenance(uuid.uuid4(), page_number=1, char_start=0, char_end=22),),
    )
    chunk_p2 = RetrievedChunk(
        chunk_id=shared_id,
        document_id=doc_id,
        original_filename="paper.pdf",
        chunk_index=0,
        content="Identical text content",
        token_count=3,
        page_start=2,
        page_end=2,
        page_spans=(PageProvenance(uuid.uuid4(), page_number=2, char_start=0, char_end=22),),
    )

    bm25 = [
        RankedChunk(chunk=chunk_p1, rank=1, score=11.0, source="bm25"),
        RankedChunk(chunk=chunk_p2, rank=2, score=9.5, source="bm25"),
    ]

    with pytest.raises(ValueError, match="Conflicting RetrievedChunk metadata.*bm25"):
        reciprocal_rank_fusion([], bm25)


def test_rrf_rejects_same_chunk_id_with_conflicting_metadata_across_retrievers() -> None:
    shared_id = uuid.uuid4()
    chunk_sem = _make_chunk(chunk_id=shared_id, filename="paper_a.pdf", page_start=1, page_end=1)
    chunk_bm25 = _make_chunk(chunk_id=shared_id, filename="paper_b.pdf", page_start=2, page_end=2)

    semantic = [RankedChunk(chunk=chunk_sem, rank=1, score=0.91, source="semantic")]
    bm25 = [RankedChunk(chunk=chunk_bm25, rank=1, score=12.0, source="bm25")]

    with pytest.raises(
        ValueError,
        match="Conflicting RetrievedChunk metadata.*across semantic and bm25",
    ):
        reciprocal_rank_fusion(semantic, bm25)


def test_rrf_and_dtos_reject_boolean_rank_and_score() -> None:
    chunk = _make_chunk()

    with pytest.raises(ValueError, match="rank"):
        RankedChunk(chunk=chunk, rank=True, score=0.5, source="semantic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="score"):
        RankedChunk(chunk=chunk, rank=1, score=True, source="semantic")  # type: ignore[arg-type]

    # Also verify defensive guard inside rrf.py if a non-DTO stub bypasses RankedChunk
    fake_bool_rank = type(
        "FakeRanked",
        (),
        {"chunk": chunk, "rank": True, "score": 0.5, "source": "semantic"},
    )()
    fake_bool_score = type(
        "FakeRanked",
        (),
        {"chunk": chunk, "rank": 1, "score": False, "source": "bm25"},
    )()

    with pytest.raises(ValueError, match="ranks"):
        reciprocal_rank_fusion([fake_bool_rank], [])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="scores"):
        reciprocal_rank_fusion([], [fake_bool_score])  # type: ignore[list-item]
