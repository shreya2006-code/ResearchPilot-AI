"""Token-aware, structure-aware overlapping text chunker with page-level provenance."""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

_PARAGRAPH_SPLIT_RE = re.compile(r"\r?\n\s*\r?\n+")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'“])")


class TokenizerProtocol(Protocol):
    """Minimal tokenizer interface enabling model-aligned chunking and fast test doubles."""

    def count_tokens(self, text: str) -> int:
        """Return the number of model tokens in ``text`` (excluding special tokens)."""
        ...

    def split_by_tokens(
        self,
        text: str,
        max_tokens: int,
    ) -> list[tuple[str, int, int]]:
        """Split ``text`` into slices of at most ``max_tokens`` returning ``(slice, start, end)``."""
        ...

    def tail_by_tokens(
        self,
        text: str,
        max_tokens: int,
    ) -> tuple[str, int, int] | None:
        """Return the trailing slice of ``text`` up to ``max_tokens`` as ``(slice, start, end)``."""
        ...


class HuggingFaceTokenizer:
    """Lazy wrapper around a HuggingFace fast tokenizer aligned to the embedding model."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._tokenizer: Any | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self._model_name,
                use_fast=True,
            )
        return self._tokenizer

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        tokenizer = self._get_tokenizer()
        encoded = tokenizer.encode(text, add_special_tokens=False)
        return len(encoded)

    def split_by_tokens(
        self,
        text: str,
        max_tokens: int,
    ) -> list[tuple[str, int, int]]:
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1.")
        if not text.strip():
            return []

        tokenizer = self._get_tokenizer()
        encoding = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        offsets: list[tuple[int, int]] = [
            (start, end)
            for start, end in encoding["offset_mapping"]
            if end > start
        ]
        if not offsets:
            return []

        slices: list[tuple[str, int, int]] = []
        for idx in range(0, len(offsets), max_tokens):
            window = offsets[idx : idx + max_tokens]
            start = window[0][0]
            end = window[-1][1]
            segment, adj_start, adj_end = _trim_with_offsets(text, start, end)
            if segment:
                slices.append((segment, adj_start, adj_end))
        return slices

    def tail_by_tokens(
        self,
        text: str,
        max_tokens: int,
    ) -> tuple[str, int, int] | None:
        if max_tokens < 1 or not text.strip():
            return None

        tokenizer = self._get_tokenizer()
        encoding = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        offsets: list[tuple[int, int]] = [
            (start, end)
            for start, end in encoding["offset_mapping"]
            if end > start
        ]
        if not offsets:
            return None

        window = offsets[-max_tokens:]
        segment, adj_start, adj_end = _trim_with_offsets(
            text,
            window[0][0],
            window[-1][1],
        )
        if not segment:
            return None
        return (segment, adj_start, adj_end)


@dataclass(frozen=True, slots=True)
class PageTextInput:
    """Extracted text for a single document page supplied to the chunker."""

    document_page_id: uuid.UUID
    page_number: int
    text: str


@dataclass(frozen=True, slots=True)
class ChunkPageSpan:
    """Exact character span within one source page that contributed to a chunk."""

    document_page_id: uuid.UUID
    page_number: int
    char_start: int
    char_end: int


@dataclass(frozen=True, slots=True)
class TextChunk:
    """A token-bounded chunk with exact multi-page provenance metadata."""

    chunk_index: int
    content: str
    token_count: int
    char_count: int
    page_start: int
    page_end: int
    page_spans: tuple[ChunkPageSpan, ...]


@dataclass(frozen=True, slots=True)
class _AtomicSpan:
    """Internal sentence/slice unit anchored to exact offsets in a source page."""

    document_page_id: uuid.UUID
    page_number: int
    text: str
    char_start: int
    char_end: int
    token_count: int
    is_paragraph_start: bool


def _trim_with_offsets(text: str, start: int, end: int) -> tuple[str, int, int]:
    """Strip leading/trailing whitespace from ``text[start:end]`` while updating offsets."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return text[start:end], start, end


def _iter_paragraph_spans(text: str) -> list[tuple[int, int]]:
    """Return exact ``(start, end)`` offsets of non-empty paragraphs in ``text``."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for match in _PARAGRAPH_SPLIT_RE.finditer(text):
        seg, start, end = _trim_with_offsets(text, pos, match.start())
        if seg:
            spans.append((start, end))
        pos = match.end()
    seg, start, end = _trim_with_offsets(text, pos, len(text))
    if seg:
        spans.append((start, end))
    return spans


def _iter_sentence_spans(
    text: str,
    para_start: int,
    para_end: int,
) -> list[tuple[int, int]]:
    """Return exact ``(start, end)`` offsets of sentences inside ``text[para_start:para_end]``."""
    paragraph = text[para_start:para_end]
    spans: list[tuple[int, int]] = []
    pos = 0
    for match in _SENTENCE_BOUNDARY_RE.finditer(paragraph):
        seg, start, end = _trim_with_offsets(
            text,
            para_start + pos,
            para_start + match.start(),
        )
        if seg:
            spans.append((start, end))
        pos = match.end()
    seg, start, end = _trim_with_offsets(text, para_start + pos, para_end)
    if seg:
        spans.append((start, end))
    return spans


def _join_spans(spans: Sequence[_AtomicSpan]) -> str:
    """Join atomic spans cleanly, preserving paragraph and page breaks."""
    parts: list[str] = []
    prev_page: int | None = None
    for idx, span in enumerate(spans):
        if idx > 0:
            if span.is_paragraph_start or span.page_number != prev_page:
                parts.append("\n\n")
            else:
                parts.append(" ")
        parts.append(span.text)
        prev_page = span.page_number
    return "".join(parts)


def _aggregate_page_spans(spans: Sequence[_AtomicSpan]) -> tuple[ChunkPageSpan, ...]:
    """Merge per-span offsets into one exact ``ChunkPageSpan`` per contributing page."""
    by_page: dict[tuple[uuid.UUID, int], list[int]] = {}
    order: list[tuple[uuid.UUID, int]] = []
    for span in spans:
        key = (span.document_page_id, span.page_number)
        if key not in by_page:
            by_page[key] = [span.char_start, span.char_end]
            order.append(key)
        else:
            bounds = by_page[key]
            bounds[0] = min(bounds[0], span.char_start)
            bounds[1] = max(bounds[1], span.char_end)

    return tuple(
        ChunkPageSpan(
            document_page_id=page_id,
            page_number=page_number,
            char_start=by_page[(page_id, page_number)][0],
            char_end=by_page[(page_id, page_number)][1],
        )
        for page_id, page_number in sorted(order, key=lambda item: item[1])
    )


class TokenAwareChunker:
    """Splits ordered extracted pages into token-bounded overlapping chunks."""

    def __init__(
        self,
        tokenizer: TokenizerProtocol,
        *,
        target_tokens: int = 360,
        max_tokens: int = 450,
        overlap_tokens: int = 64,
    ) -> None:
        if target_tokens < 1:
            raise ValueError("target_tokens must be at least 1.")
        if max_tokens < target_tokens:
            raise ValueError("max_tokens must be >= target_tokens.")
        if overlap_tokens < 0 or overlap_tokens >= target_tokens:
            raise ValueError("overlap_tokens must satisfy 0 <= overlap_tokens < target_tokens.")

        self._tokenizer = tokenizer
        self._target_tokens = target_tokens
        self._max_tokens = max_tokens
        self._overlap_tokens = overlap_tokens

    def chunk_pages(self, pages: Sequence[PageTextInput]) -> list[TextChunk]:
        """Chunk ordered document pages while preserving exact multi-page provenance.

        Blank or whitespace-only pages are skipped and never cited in provenance.
        """
        ordered_pages = sorted(pages, key=lambda page: page.page_number)
        atomic_spans = self._build_atomic_spans(ordered_pages)
        if not atomic_spans:
            return []

        chunks: list[TextChunk] = []
        start_idx = 0
        leading_overlap: list[_AtomicSpan] = []

        while start_idx < len(atomic_spans):
            current_spans: list[_AtomicSpan] = list(leading_overlap)
            leading_overlap = []

            end_idx = start_idx
            while end_idx < len(atomic_spans):
                candidate_span = atomic_spans[end_idx]
                candidate_spans = [*current_spans, candidate_span]
                candidate_text = _join_spans(candidate_spans)
                candidate_tokens = self._tokenizer.count_tokens(candidate_text)

                if not current_spans:
                    # Always accept at least one span; guaranteed <= max_tokens.
                    current_spans = candidate_spans
                    end_idx += 1
                    continue

                if candidate_tokens <= self._target_tokens:
                    current_spans = candidate_spans
                    end_idx += 1
                    continue

                # If we only had overlap spans so far and haven't consumed any new
                # span from start_idx yet, accept the new span up to max_tokens,
                # or drop overlap if needed so we always make forward progress.
                if end_idx == start_idx:
                    if candidate_tokens <= self._max_tokens:
                        current_spans = candidate_spans
                        end_idx += 1
                    else:
                        current_spans = [candidate_span]
                        end_idx += 1
                break

            content = _join_spans(current_spans)
            token_count = self._tokenizer.count_tokens(content)
            page_spans = _aggregate_page_spans(current_spans)

            chunks.append(
                TextChunk(
                    chunk_index=len(chunks),
                    content=content,
                    token_count=token_count,
                    char_count=len(content),
                    page_start=page_spans[0].page_number,
                    page_end=page_spans[-1].page_number,
                    page_spans=page_spans,
                )
            )

            if end_idx >= len(atomic_spans):
                break

            start_idx, leading_overlap = self._compute_next_step(
                atomic_spans=atomic_spans,
                chunk_start_idx=start_idx,
                chunk_end_idx=end_idx,
            )

        return chunks

    def _build_atomic_spans(
        self,
        ordered_pages: Sequence[PageTextInput],
    ) -> list[_AtomicSpan]:
        spans: list[_AtomicSpan] = []
        for page in ordered_pages:
            if not page.text or not page.text.strip():
                continue

            for para_start, para_end in _iter_paragraph_spans(page.text):
                sentence_spans = _iter_sentence_spans(page.text, para_start, para_end)
                for sent_idx, (sent_start, sent_end) in enumerate(sentence_spans):
                    sent_text = page.text[sent_start:sent_end]
                    sent_tokens = self._tokenizer.count_tokens(sent_text)
                    if sent_tokens <= self._max_tokens:
                        spans.append(
                            _AtomicSpan(
                                document_page_id=page.document_page_id,
                                page_number=page.page_number,
                                text=sent_text,
                                char_start=sent_start,
                                char_end=sent_end,
                                token_count=max(sent_tokens, 1),
                                is_paragraph_start=(sent_idx == 0),
                            )
                        )
                    else:
                        slice_budget = max(1, self._target_tokens - self._overlap_tokens)
                        sub_slices = self._tokenizer.split_by_tokens(
                            sent_text,
                            slice_budget,
                        )
                        for sub_idx, (sub_text, rel_start, rel_end) in enumerate(
                            sub_slices
                        ):
                            sub_tokens = self._tokenizer.count_tokens(sub_text)
                            spans.append(
                                _AtomicSpan(
                                    document_page_id=page.document_page_id,
                                    page_number=page.page_number,
                                    text=sub_text,
                                    char_start=sent_start + rel_start,
                                    char_end=sent_start + rel_end,
                                    token_count=max(sub_tokens, 1),
                                    is_paragraph_start=(sent_idx == 0 and sub_idx == 0),
                                )
                            )
        return spans

    def _compute_next_step(
        self,
        *,
        atomic_spans: Sequence[_AtomicSpan],
        chunk_start_idx: int,
        chunk_end_idx: int,
    ) -> tuple[int, list[_AtomicSpan]]:
        """Determine the next span index and optional tail-sliced overlap spans.

        Always advances strictly past ``chunk_start_idx`` to guarantee termination.
        """
        if self._overlap_tokens == 0:
            return chunk_end_idx, []

        # Collect trailing whole spans within overlap_tokens, without stepping
        # back to chunk_start_idx (which would repeat the same chunk).
        overlap_start = chunk_end_idx
        while overlap_start - 1 > chunk_start_idx:
            candidate_overlap = atomic_spans[overlap_start - 1 : chunk_end_idx]
            candidate_tokens = self._tokenizer.count_tokens(_join_spans(candidate_overlap))
            if candidate_tokens <= self._overlap_tokens:
                overlap_start -= 1
            else:
                break

        if overlap_start < chunk_end_idx:
            return overlap_start, []

        # Fallback when the final span alone exceeds overlap_tokens: slice its
        # trailing tokens with exact source character offsets.
        last_span = atomic_spans[chunk_end_idx - 1]
        tail = self._tokenizer.tail_by_tokens(last_span.text, self._overlap_tokens)
        if tail is None:
            return chunk_end_idx, []

        tail_text, rel_start, rel_end = tail
        tail_span = _AtomicSpan(
            document_page_id=last_span.document_page_id,
            page_number=last_span.page_number,
            text=tail_text,
            char_start=last_span.char_start + rel_start,
            char_end=last_span.char_start + rel_end,
            token_count=max(self._tokenizer.count_tokens(tail_text), 1),
            is_paragraph_start=False,
        )
        return chunk_end_idx, [tail_span]
