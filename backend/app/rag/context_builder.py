"""Token- and chunk-bounded context builder preserving document and page provenance."""

from __future__ import annotations

import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from app.rag.retrieval_types import HybridSearchHit, PageProvenance

_PASSAGE_BEGIN_DELIMITER = "--- BEGIN UNTRUSTED PASSAGE TEXT ---"
_PASSAGE_END_DELIMITER = "--- END UNTRUSTED PASSAGE TEXT ---"
_DOCUMENT_SEPARATOR = "============================================================"
_UNTRUSTED_LINE_PREFIX = "| "

_LINE_BREAK_RE = re.compile(r"\r\n|[\r\x0b\x0c\x1c-\x1e\x85\u2028\u2029]")
_EMBEDDED_BOUNDARY_RE = re.compile(
    r"(?i)-{3,}\s*(?:begin|end)\s+untrusted\s+passage\s+text\s*-{3,}"
)
_EMBEDDED_SOURCE_HEADER_RE = re.compile(
    r"(?i)={3,}\s*source\s*(?:\[[^\]]*\])?\s*={0,}"
)


def _normalize_dedup_text(text: str) -> str:
    return " ".join(text.split()).lower()


def _sanitize_header_value(value: str) -> str:
    """Prevent filenames or metadata strings from injecting synthetic header lines."""
    collapsed = " ".join(_LINE_BREAK_RE.sub(" ", value).split())
    collapsed = _EMBEDDED_BOUNDARY_RE.sub("[escaped-passage-delimiter]", collapsed)
    collapsed = _EMBEDDED_SOURCE_HEADER_RE.sub("[escaped-source-header]", collapsed)
    return collapsed


def _format_untrusted_passage(content: str) -> str:
    """Render untrusted PDF text so it cannot impersonate prompt headers or delimiters.

    Normalizes all ASCII and Unicode line breaks (CRLF, CR, VT, FF, FS/GS/RS,
    NEL, LS, PS), neutralizes embedded boundary/source-header markers, and
    prefixes every resulting line with ``| `` so no line inside a passage can
    start at column 0 with a trusted header or delimiter. Does not mutate
    ``ContextSource.content``.
    """
    normalized = _LINE_BREAK_RE.sub("\n", content)
    escaped = _EMBEDDED_BOUNDARY_RE.sub("[escaped-passage-delimiter]", normalized)
    escaped = _EMBEDDED_SOURCE_HEADER_RE.sub("[escaped-source-header]", escaped)
    return "\n".join(f"{_UNTRUSTED_LINE_PREFIX}{line}" for line in escaped.split("\n"))


def _resolve_page_numbers(
    page_start: int,
    page_end: int,
    page_spans: tuple[PageProvenance, ...],
) -> tuple[int, ...]:
    """Return exact 1-based page numbers from provenance spans when available."""
    if page_spans:
        return tuple(sorted({span.page_number for span in page_spans}))
    return tuple(range(page_start, page_end + 1))


@dataclass(frozen=True, slots=True)
class ContextSource:
    """One verified retrieved passage assigned a deterministic prompt label (S1..Sk)."""

    source_label: str
    hit: HybridSearchHit
    page_numbers: tuple[int, ...]

    @property
    def chunk_id(self) -> uuid.UUID:
        return self.hit.chunk.chunk_id

    @property
    def document_id(self) -> uuid.UUID:
        return self.hit.chunk.document_id

    @property
    def original_filename(self) -> str:
        return self.hit.chunk.original_filename

    @property
    def chunk_index(self) -> int:
        return self.hit.chunk.chunk_index

    @property
    def content(self) -> str:
        return self.hit.chunk.content

    @property
    def token_count(self) -> int:
        return self.hit.chunk.token_count

    @property
    def page_start(self) -> int:
        return self.hit.chunk.page_start

    @property
    def page_end(self) -> int:
        return self.hit.chunk.page_end

    @property
    def page_spans(self) -> tuple[PageProvenance, ...]:
        return self.hit.chunk.page_spans


@dataclass(frozen=True, slots=True)
class BuiltContext:
    """Structured prompt context and lookup maps used for post-generation citation verification."""

    formatted_context: str
    sources: tuple[ContextSource, ...]
    sources_by_label: Mapping[str, ContextSource]
    sources_by_chunk_id: Mapping[uuid.UUID, ContextSource]
    total_tokens: int
    dropped_duplicates: int
    dropped_by_budget: int

    @property
    def is_empty(self) -> bool:
        return len(self.sources) == 0


class ContextBuilder:
    """Constructs bounded, clearly delimited research context from HybridSearchHit items.

    - Preserves ranked retrieval/rerank order.
    - Deduplicates by ``chunk_id`` and by identical normalized passage text within
      the same document.
    - Enforces ``max_chunks`` and ``max_tokens`` strictly without fabricating metadata.
    - Separates passages from different documents and wraps untrusted PDF text in
      explicit data delimiters.
    """

    def __init__(
        self,
        *,
        max_chunks: int = 8,
        max_tokens: int = 3000,
    ) -> None:
        if isinstance(max_chunks, bool) or not isinstance(max_chunks, int) or max_chunks < 1:
            raise ValueError("max_chunks must be an integer >= 1.")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be an integer >= 1.")

        self._max_chunks = max_chunks
        self._max_tokens = max_tokens

    @property
    def max_chunks(self) -> int:
        return self._max_chunks

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    def build(self, hits: Sequence[HybridSearchHit]) -> BuiltContext:
        """Select, deduplicate, and format ranked hits within configured limits."""
        if not hits:
            return BuiltContext(
                formatted_context="",
                sources=(),
                sources_by_label={},
                sources_by_chunk_id={},
                total_tokens=0,
                dropped_duplicates=0,
                dropped_by_budget=0,
            )

        selected_sources: list[ContextSource] = []
        sources_by_label: dict[str, ContextSource] = {}
        sources_by_chunk_id: dict[uuid.UUID, ContextSource] = {}
        seen_chunk_ids: set[uuid.UUID] = set()
        seen_doc_text: set[tuple[uuid.UUID, str]] = set()

        total_tokens = 0
        dropped_duplicates = 0
        dropped_by_budget = 0

        for hit in hits:
            chunk = hit.chunk
            doc_text_key = (chunk.document_id, _normalize_dedup_text(chunk.content))
            if chunk.chunk_id in seen_chunk_ids or doc_text_key in seen_doc_text:
                dropped_duplicates += 1
                continue

            if len(selected_sources) >= self._max_chunks:
                dropped_by_budget += 1
                continue

            if total_tokens + chunk.token_count > self._max_tokens:
                dropped_by_budget += 1
                continue

            seen_chunk_ids.add(chunk.chunk_id)
            seen_doc_text.add(doc_text_key)

            label = f"S{len(selected_sources) + 1}"
            page_numbers = _resolve_page_numbers(
                chunk.page_start,
                chunk.page_end,
                chunk.page_spans,
            )
            source = ContextSource(
                source_label=label,
                hit=hit,
                page_numbers=page_numbers,
            )
            selected_sources.append(source)
            sources_by_label[label] = source
            sources_by_chunk_id[chunk.chunk_id] = source
            total_tokens += chunk.token_count

        formatted = self._format_sources(selected_sources)
        return BuiltContext(
            formatted_context=formatted,
            sources=tuple(selected_sources),
            sources_by_label=sources_by_label,
            sources_by_chunk_id=sources_by_chunk_id,
            total_tokens=total_tokens,
            dropped_duplicates=dropped_duplicates,
            dropped_by_budget=dropped_by_budget,
        )

    @staticmethod
    def _format_sources(sources: Sequence[ContextSource]) -> str:
        if not sources:
            return ""

        blocks: list[str] = []
        previous_doc_id: uuid.UUID | None = None

        for source in sources:
            lines: list[str] = []
            if previous_doc_id is not None and source.document_id != previous_doc_id:
                lines.append(_DOCUMENT_SEPARATOR)
            lines.append(f"=== SOURCE [{source.source_label}] ===")
            lines.append(
                f"Document Filename: {_sanitize_header_value(source.original_filename)}"
            )
            lines.append(f"Document ID: {source.document_id}")
            lines.append(f"Chunk ID: {source.chunk_id}")
            page_list = ", ".join(str(p) for p in source.page_numbers)
            lines.append(
                f"Pages: {source.page_start}-{source.page_end} (exact pages: {page_list})"
            )
            lines.append(_PASSAGE_BEGIN_DELIMITER)
            lines.append(_format_untrusted_passage(source.content))
            lines.append(_PASSAGE_END_DELIMITER)
            blocks.append("\n".join(lines))
            previous_doc_id = source.document_id

        return "\n\n".join(blocks)
