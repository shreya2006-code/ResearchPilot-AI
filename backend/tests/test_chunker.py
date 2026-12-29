"""Unit tests for token-aware overlapping text chunking and page provenance."""

from __future__ import annotations

import re
import uuid

import pytest

from app.rag.chunker import PageTextInput, TokenAwareChunker

_WORD_RE = re.compile(r"\S+")


class MockWhitespaceTokenizer:
    """Fast deterministic tokenizer treating whitespace-delimited words as tokens."""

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
            start = window[0].start()
            end = window[-1].end()
            slices.append((text[start:end], start, end))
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
        start = window[0].start()
        end = window[-1].end()
        return (text[start:end], start, end)


def test_chunker_validates_configuration_bounds() -> None:
    tokenizer = MockWhitespaceTokenizer()
    with pytest.raises(ValueError):
        TokenAwareChunker(tokenizer, target_tokens=0, max_tokens=10, overlap_tokens=0)
    with pytest.raises(ValueError):
        TokenAwareChunker(tokenizer, target_tokens=20, max_tokens=10, overlap_tokens=2)
    with pytest.raises(ValueError):
        TokenAwareChunker(tokenizer, target_tokens=10, max_tokens=20, overlap_tokens=10)


def test_chunker_handles_empty_and_whitespace_only_pages() -> None:
    chunker = TokenAwareChunker(
        MockWhitespaceTokenizer(),
        target_tokens=20,
        max_tokens=30,
        overlap_tokens=4,
    )
    pages = [
        PageTextInput(uuid.uuid4(), 1, ""),
        PageTextInput(uuid.uuid4(), 2, "   \n\n\t  "),
    ]
    assert chunker.chunk_pages(pages) == []


def test_chunker_enforces_token_limits_and_overlap_continuity() -> None:
    tokenizer = MockWhitespaceTokenizer()
    chunker = TokenAwareChunker(
        tokenizer,
        target_tokens=12,
        max_tokens=16,
        overlap_tokens=4,
    )
    sentences = [
        "Sentence one introduces transformer self attention.",  # 6 words
        "Sentence two evaluates benchmark accuracy results.",  # 6 words
        "Sentence three analyzes ablation study variance.",  # 6 words
        "Sentence four compares baseline retrieval latency.",  # 6 words
    ]
    page_id = uuid.uuid4()
    page_text = " ".join(sentences)
    chunks = chunker.chunk_pages([PageTextInput(page_id, 1, page_text)])

    assert len(chunks) >= 2
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert 1 <= chunk.token_count <= 16
        assert chunk.char_count == len(chunk.content)
        assert chunk.page_start == 1
        assert chunk.page_end == 1
        assert len(chunk.page_spans) == 1
        span = chunk.page_spans[0]
        assert span.document_page_id == page_id
        assert span.page_number == 1
        assert 0 <= span.char_start < span.char_end <= len(page_text)

    # Adjacent chunks must share overlapping trailing words from the prior chunk
    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        prev_tail_words = set(prev_chunk.content.split()[-6:])
        next_head_words = set(next_chunk.content.split()[:6])
        assert prev_tail_words & next_head_words


def test_chunker_preserves_exact_cross_page_provenance_and_skips_blank_pages() -> None:
    tokenizer = MockWhitespaceTokenizer()
    chunker = TokenAwareChunker(
        tokenizer,
        target_tokens=15,
        max_tokens=20,
        overlap_tokens=3,
    )
    page1_id = uuid.uuid4()
    page2_id = uuid.uuid4()  # Blank figure page
    page3_id = uuid.uuid4()

    page1_text = "First page contains introductory methodology claims."  # 6 words
    page2_text = "   \n  "  # Blank page - must NEVER be cited
    page3_text = "Third page continues the experimental proof section."  # 7 words

    # Pass pages out of order to verify internal page_number sorting
    chunks = chunker.chunk_pages(
        [
            PageTextInput(page3_id, 3, page3_text),
            PageTextInput(page1_id, 1, page1_text),
            PageTextInput(page2_id, 2, page2_text),
        ]
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.page_start == 1
    assert chunk.page_end == 3
    # Blank page 2 must NOT appear in page_spans
    assert [span.page_number for span in chunk.page_spans] == [1, 3]
    assert [span.document_page_id for span in chunk.page_spans] == [page1_id, page3_id]

    span_p1, span_p3 = chunk.page_spans
    assert page1_text[span_p1.char_start : span_p1.char_end] == page1_text
    assert page3_text[span_p3.char_start : span_p3.char_end] == page3_text


def test_chunker_splits_oversized_single_sentence_with_exact_offsets_and_tail_overlap() -> None:
    tokenizer = MockWhitespaceTokenizer()
    chunker = TokenAwareChunker(
        tokenizer,
        target_tokens=8,
        max_tokens=10,
        overlap_tokens=3,
    )
    page_id = uuid.uuid4()
    long_sentence = " ".join(f"tok{i}" for i in range(25))

    chunks = chunker.chunk_pages([PageTextInput(page_id, 1, long_sentence)])

    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.token_count <= 10
        span = chunk.page_spans[0]
        assert long_sentence[span.char_start : span.char_end] == chunk.content

    # Tail overlap fallback must carry trailing tokens into the next chunk
    assert "tok4" in chunks[0].content
    assert "tok4" in chunks[1].content
    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        prev_words = prev_chunk.content.split()
        next_words = next_chunk.content.split()
        assert prev_words[-3:] == next_words[:3]


def test_huggingface_tokenizer_wrapper_with_mocked_backend() -> None:
    from app.rag.chunker import HuggingFaceTokenizer

    class FakeFastTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            assert add_special_tokens is False
            return list(range(len(text.split())))

        def __call__(
            self,
            text: str,
            *,
            add_special_tokens: bool = False,
            return_offsets_mapping: bool = False,
            truncation: bool = False,
        ) -> dict[str, list[tuple[int, int]]]:
            assert add_special_tokens is False
            assert return_offsets_mapping is True
            assert truncation is False
            return {
                "offset_mapping": [(m.start(), m.end()) for m in _WORD_RE.finditer(text)]
            }

    wrapper = HuggingFaceTokenizer("BAAI/bge-small-en-v1.5")
    wrapper._tokenizer = FakeFastTokenizer()

    text = "one two three four five"
    assert wrapper.count_tokens(text) == 5
    assert wrapper.split_by_tokens(text, 2) == [
        ("one two", 0, 7),
        ("three four", 8, 18),
        ("five", 19, 23),
    ]
    assert wrapper.tail_by_tokens(text, 2) == ("four five", 14, 23)


def test_chunker_output_is_deterministic() -> None:
    tokenizer = MockWhitespaceTokenizer()
    chunker = TokenAwareChunker(
        tokenizer,
        target_tokens=10,
        max_tokens=14,
        overlap_tokens=3,
    )
    pages = [
        PageTextInput(uuid.uuid4(), 1, "Alpha beta gamma delta. Epsilon zeta eta theta."),
        PageTextInput(uuid.uuid4(), 2, "Iota kappa lambda mu. Nu xi omicron pi."),
    ]

    first = chunker.chunk_pages(pages)
    second = chunker.chunk_pages(pages)
    assert first == second
