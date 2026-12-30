"""Grounded scientific answer generation service with strict citation verification."""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Sequence, Set as AbstractSet
from dataclasses import dataclass

from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.llm.base import LLMProvider
from app.llm.exceptions import LLMResponseParseError
from app.llm.types import (
    AnswerStatus,
    LLMAnswerOutput,
    LLMCitationOutput,
    LLMGenerationRequest,
    LLMGenerationResponse,
    LLMUsage,
)
from app.rag.context_builder import BuiltContext, ContextBuilder
from app.rag.prompt_builder import GroundedPromptBuilder
from app.rag.retrieval_types import (
    HybridSearchHit,
    PageProvenance,
    RetrievalMode,
)
from app.services.hybrid_retrieval import HybridRetrievalService, HybridSearchResult

logger = logging.getLogger(__name__)

_MAX_QUOTE_LENGTH = 500
_NO_CONTEXT_ANSWER = (
    "No relevant indexed research passages were found to answer this question."
)
_UNVERIFIED_CITATIONS_ANSWER = (
    "Unable to provide a verified grounded answer because the generated response "
    "contained unverified, malformed, or missing citations."
)

# Accepted inline citation syntax:
#   - Single source label: [S1], [S2], ... (1-based positive integer, case-insensitive)
#   - Multi-source group: [S1, S2], [S1; S2], [S1, S2, S3]
# Ordinary scientific, chemical, mathematical, and NLP bracket notation such as
# [0, 1], [-1, 1], [1], [B, L, D], [Na+], [S], [CLS], [SEP], [MASK], [Section 3],
# [s_t, a_t], [S_max], [Table S1], [Fig. S1], and [Supplementary Table S1]
# is intentionally ignored and not treated as source citations.
_BRACKET_SPAN_RE = re.compile(r"\[([^\[\]]+)\]")
_VALID_SOURCE_TOKEN_RE = re.compile(r"^[Ss]([1-9]\d*)$")
_SCIENTIFIC_SUPPLEMENTARY_REF_RE = re.compile(
    r"^(?:supplementary|supp\.?)?\s*"
    r"(?:tables?|tab\.?|figures?|figs?\.?|appendix|app\.?|sections?|sec\.?|"
    r"eqs?\.?|equations?|algorithms?|alg\.?|data|files?|movies?|notes?)\s+"
    r"s\d+[a-z]?(?:\s*(?:[-\u2013]|and)\s*s?\d+[a-z]?)?$",
    re.IGNORECASE,
)
_SUSPECT_SOURCE_SEARCH_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?:"
    r"s(?:\s*[+-]?\d|_[+-]?\d|#)"
    r"|source\s*[:_#-]?\s*\d"
    r")",
    re.IGNORECASE,
)
_QUOTE_WRAPPERS = (
    ('"', '"'),
    ("'", "'"),
    ("\u201c", "\u201d"),
)


@dataclass(frozen=True, slots=True)
class VerifiedCitation:
    """A citation strictly validated against and hydrated from a retrieved ContextSource."""

    source_label: str
    document_id: uuid.UUID
    chunk_id: uuid.UUID
    original_filename: str
    chunk_index: int
    page_start: int
    page_end: int
    page_numbers: tuple[int, ...]
    page_spans: tuple[PageProvenance, ...]
    quote: str | None = None


@dataclass(frozen=True, slots=True)
class CitationValidationResult:
    """Outcome of validating LLM-emitted citations against the built retrieval context."""

    verified_citations: tuple[VerifiedCitation, ...]
    rejected_count: int
    rejection_reasons: tuple[str, ...]
    unverified_quote_count: int = 0


@dataclass(frozen=True, slots=True)
class InlineCitationValidationResult:
    """Outcome of validating inline ``[S#]`` citation markers in generated answer text."""

    referenced_labels: tuple[str, ...]
    invalid_markers: tuple[str, ...]
    rejection_reasons: tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        return len(self.invalid_markers) == 0


@dataclass(frozen=True, slots=True)
class AnswerGenerationResult:
    """Immutable end-to-end grounded QA result returned by AnswerGenerationService."""

    question: str
    status: AnswerStatus
    answer: str
    citations: tuple[VerifiedCitation, ...]
    retrieval_mode: RetrievalMode
    reranked: bool
    rerank_model: str | None
    context_chunk_count: int
    context_token_count: int
    retrieved_hits: tuple[HybridSearchHit, ...]
    llm_provider: str | None = None
    llm_model: str | None = None
    usage: LLMUsage | None = None
    rejected_citation_count: int = 0
    rejected_inline_citation_count: int = 0


def _strip_optional_json_fence(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return text


def parse_llm_answer_output(response: LLMGenerationResponse) -> LLMAnswerOutput:
    """Parse and schema-validate the LLM provider's response into ``LLMAnswerOutput``."""
    if isinstance(response.parsed, LLMAnswerOutput):
        return response.parsed

    cleaned = _strip_optional_json_fence(response.text)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.warning("Failed to decode LLM JSON response (%s).", type(exc).__name__)
        raise LLMResponseParseError(
            "The language model returned malformed JSON output."
        ) from exc

    if not isinstance(payload, dict):
        raise LLMResponseParseError(
            "The language model output must be a JSON object."
        )

    try:
        return LLMAnswerOutput.model_validate(payload)
    except ValidationError as exc:
        logger.warning("LLM JSON response failed schema validation.")
        raise LLMResponseParseError(
            "The language model output did not match the expected answer schema."
        ) from exc


def _normalize_source_label(raw_label: str) -> str:
    cleaned = raw_label.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    return cleaned.upper()


def _verify_quote_against_passage(
    raw_quote: str | None,
    passage_content: str,
) -> str | None:
    """Verify an LLM-supplied quote verbatim against ``passage_content``.

    Returns the exact verbatim substring from ``passage_content`` (allowing
    benign whitespace normalization such as PDF line-wrap differences) capped at
    ``_MAX_QUOTE_LENGTH``. Returns ``None`` when the quote does not appear in the
    passage; never invents replacement text.
    """
    if raw_quote is None:
        return None
    candidate = raw_quote.strip()
    for open_q, close_q in _QUOTE_WRAPPERS:
        if (
            len(candidate) >= 2
            and candidate.startswith(open_q)
            and candidate.endswith(close_q)
        ):
            candidate = candidate[1:-1].strip()
            break
    if not candidate:
        return None

    # Fast exact substring path
    if candidate in passage_content:
        return candidate[:_MAX_QUOTE_LENGTH]

    # Linear-time whitespace-normalized lookup returning the exact slice from passage_content
    norm_candidate = " ".join(candidate.split())
    if not norm_candidate:
        return None

    norm_chars: list[str] = []
    orig_indices: list[int] = []
    in_ws = False
    for idx, ch in enumerate(passage_content):
        if ch.isspace():
            if norm_chars and not in_ws:
                norm_chars.append(" ")
                orig_indices.append(idx)
            in_ws = True
        else:
            norm_chars.append(ch)
            orig_indices.append(idx)
            in_ws = False

    norm_passage = "".join(norm_chars).rstrip(" ")
    pos = norm_passage.find(norm_candidate)
    if pos == -1:
        return None

    start_orig = orig_indices[pos]
    end_orig = orig_indices[pos + len(norm_candidate) - 1] + 1
    return passage_content[start_orig:end_orig][:_MAX_QUOTE_LENGTH]


def validate_inline_citations(
    answer_text: str,
    verified_labels: AbstractSet[str],
) -> InlineCitationValidationResult:
    """Validate all inline source-citation markers in ``answer_text``.

    Accepted citation syntax:
    - ``[S1]``, ``[S2]``, ... (positive 1-based integer, case-insensitive)
    - Comma- or semicolon-separated groups of valid labels: ``[S1, S2]``, ``[S1; S2]``

    Every inline citation marker must reference a label in ``verified_labels``
    (sources whose structured citations passed server-side verification).
    Unknown labels (e.g. ``[S99]``), unverified context labels, and malformed
    source markers (e.g. ``[S0]``, ``[S-1]``, ``[S1a]``, ``[S#]``, ``[Source 1]``,
    ``[S1, invalid]``) are flagged as invalid. Ordinary bracketed scientific
    notation (e.g. ``[0, 1]``, ``[1]``, ``[CLS]``, ``[SEP]``, ``[Na+]``, ``[S]``,
    ``[B, L, D]``) is preserved untouched.
    """
    normalized_verified = {label.upper() for label in verified_labels}
    referenced: list[str] = []
    seen_referenced: set[str] = set()
    invalid_markers: list[str] = []
    rejection_reasons: list[str] = []

    for match in _BRACKET_SPAN_RE.finditer(answer_text):
        full_marker = match.group(0)
        inner = match.group(1).strip()
        if not inner:
            continue

        if _SCIENTIFIC_SUPPLEMENTARY_REF_RE.match(inner):
            continue

        if _SUSPECT_SOURCE_SEARCH_RE.search(inner) is None:
            continue

        raw_parts = [part.strip() for part in re.split(r"[,;]", inner)]
        marker_valid = True
        marker_labels: list[str] = []
        for part in raw_parts:
            token_match = _VALID_SOURCE_TOKEN_RE.match(part) if part else None
            if token_match is None:
                marker_valid = False
                rejection_reasons.append(
                    f"Malformed inline citation marker '{full_marker}'."
                )
                break
            canonical = f"S{token_match.group(1)}"
            if canonical not in normalized_verified:
                marker_valid = False
                rejection_reasons.append(
                    f"Unverified inline citation label '{canonical}' in '{full_marker}'."
                )
                break
            marker_labels.append(canonical)

        if not marker_valid:
            invalid_markers.append(full_marker)
            continue

        for label in marker_labels:
            if label not in seen_referenced:
                seen_referenced.add(label)
                referenced.append(label)

    return InlineCitationValidationResult(
        referenced_labels=tuple(referenced),
        invalid_markers=tuple(invalid_markers),
        rejection_reasons=tuple(rejection_reasons),
    )


def validate_and_hydrate_citations(
    raw_citations: Sequence[LLMCitationOutput],
    context: BuiltContext,
) -> CitationValidationResult:
    """Strictly verify every LLM citation against ``context`` and hydrate provenance.

    Rules:
    - ``source_id`` must map to an actual ``ContextSource`` in ``context``.
    - If ``document_id`` or ``chunk_id`` is provided, it must match the verified
      source's exact UUID; mismatches or invalid UUIDs are rejected.
    - If ``page_numbers`` is provided, every page must be an integer belonging to
      the verified source's exact pages; out-of-range or fabricated pages are
      rejected. When omitted, verified page numbers are hydrated from the source.
    - If ``quote`` is provided, it is verified verbatim against ``source.content``;
      unverified quotations are dropped to ``None`` without inventing replacements.
    - Never fabricates replacement sources or accepts unverified IDs/pages.
    """
    verified: list[VerifiedCitation] = []
    rejection_reasons: list[str] = []
    seen_index_by_key: dict[tuple[uuid.UUID, tuple[int, ...]], int] = {}
    unverified_quote_count = 0

    for raw in raw_citations:
        normalized_label = _normalize_source_label(raw.source_id)
        source = context.sources_by_label.get(normalized_label)
        if source is None:
            rejection_reasons.append(f"Unknown source_id '{raw.source_id}'.")
            continue

        if raw.document_id is not None and raw.document_id.strip():
            try:
                claimed_doc_id = uuid.UUID(raw.document_id.strip())
            except ValueError:
                rejection_reasons.append(
                    f"Malformed document_id for source {source.source_label}."
                )
                continue
            if claimed_doc_id != source.document_id:
                rejection_reasons.append(
                    f"Mismatched document_id for source {source.source_label}."
                )
                continue

        if raw.chunk_id is not None and raw.chunk_id.strip():
            try:
                claimed_chunk_id = uuid.UUID(raw.chunk_id.strip())
            except ValueError:
                rejection_reasons.append(
                    f"Malformed chunk_id for source {source.source_label}."
                )
                continue
            if claimed_chunk_id != source.chunk_id:
                rejection_reasons.append(
                    f"Mismatched chunk_id for source {source.source_label}."
                )
                continue

        valid_pages = set(source.page_numbers)
        if raw.page_numbers is not None and len(raw.page_numbers) > 0:
            if any(
                isinstance(p, bool) or not isinstance(p, int) or p not in valid_pages
                for p in raw.page_numbers
            ):
                rejection_reasons.append(
                    f"Invalid page_numbers for source {source.source_label}."
                )
                continue
            cited_pages = tuple(sorted(set(raw.page_numbers)))
        else:
            cited_pages = source.page_numbers

        verified_quote: str | None = None
        if raw.quote is not None and raw.quote.strip():
            verified_quote = _verify_quote_against_passage(raw.quote, source.content)
            if verified_quote is None:
                unverified_quote_count += 1
                logger.warning(
                    "Dropped unverified quotation for source %s.",
                    source.source_label,
                )

        dedup_key = (source.chunk_id, cited_pages)
        existing_idx = seen_index_by_key.get(dedup_key)
        if existing_idx is not None:
            existing = verified[existing_idx]
            if existing.quote is None and verified_quote is not None:
                verified[existing_idx] = VerifiedCitation(
                    source_label=existing.source_label,
                    document_id=existing.document_id,
                    chunk_id=existing.chunk_id,
                    original_filename=existing.original_filename,
                    chunk_index=existing.chunk_index,
                    page_start=existing.page_start,
                    page_end=existing.page_end,
                    page_numbers=existing.page_numbers,
                    page_spans=existing.page_spans,
                    quote=verified_quote,
                )
            continue

        seen_index_by_key[dedup_key] = len(verified)
        cited_page_set = set(cited_pages)
        cited_spans = tuple(
            span for span in source.page_spans if span.page_number in cited_page_set
        )

        verified.append(
            VerifiedCitation(
                source_label=source.source_label,
                document_id=source.document_id,
                chunk_id=source.chunk_id,
                original_filename=source.original_filename,
                chunk_index=source.chunk_index,
                page_start=source.page_start,
                page_end=source.page_end,
                page_numbers=cited_pages,
                page_spans=cited_spans,
                quote=verified_quote,
            )
        )

    return CitationValidationResult(
        verified_citations=tuple(verified),
        rejected_count=len(rejection_reasons),
        rejection_reasons=tuple(rejection_reasons),
        unverified_quote_count=unverified_quote_count,
    )


class AnswerGenerationService:
    """Coordinates retrieval, bounded context building, LLM generation, and citation verification."""

    def __init__(
        self,
        *,
        retrieval_service: HybridRetrievalService,
        llm_provider: LLMProvider,
        context_builder: ContextBuilder,
        prompt_builder: GroundedPromptBuilder | None = None,
        default_top_k: int = 8,
    ) -> None:
        if isinstance(default_top_k, bool) or not isinstance(default_top_k, int) or default_top_k < 1:
            raise ValueError("default_top_k must be an integer >= 1.")

        self._retrieval_service = retrieval_service
        self._llm_provider = llm_provider
        self._context_builder = context_builder
        self._prompt_builder = prompt_builder or GroundedPromptBuilder()
        self._default_top_k = default_top_k

    @property
    def default_top_k(self) -> int:
        return self._default_top_k

    def retrieve_for_question(
        self,
        session: Session,
        question: str,
        *,
        top_k: int | None = None,
        document_ids: Sequence[uuid.UUID] | None = None,
        mode: RetrievalMode = "hybrid",
        rerank: bool | None = None,
    ) -> HybridSearchResult:
        """Run the existing retrieval pipeline for a QA question."""
        effective_top_k = top_k if top_k is not None else self._default_top_k
        return self._retrieval_service.search(
            session,
            question,
            top_k=effective_top_k,
            document_ids=document_ids,
            mode=mode,
            rerank=rerank,
        )

    def generate_from_retrieval(
        self,
        retrieval_result: HybridSearchResult,
    ) -> AnswerGenerationResult:
        """Build bounded context, invoke the LLM provider, and verify all citations.

        Decoupled from the database ``Session`` so API endpoints can release the
        database connection before making external LLM network calls.
        """
        context = self._context_builder.build(retrieval_result.hits)
        if context.is_empty:
            return AnswerGenerationResult(
                question=retrieval_result.query,
                status="insufficient_evidence",
                answer=_NO_CONTEXT_ANSWER,
                citations=(),
                retrieval_mode=retrieval_result.mode,
                reranked=retrieval_result.reranked,
                rerank_model=retrieval_result.rerank_model,
                context_chunk_count=0,
                context_token_count=0,
                retrieved_hits=retrieval_result.hits,
                llm_provider=None,
                llm_model=None,
                usage=None,
                rejected_citation_count=0,
            )

        prompt = self._prompt_builder.build(
            question=retrieval_result.query,
            context=context,
        )
        llm_request = LLMGenerationRequest(
            system_prompt=prompt.system_prompt,
            user_prompt=prompt.user_prompt,
            response_schema=LLMAnswerOutput,
        )
        llm_response = self._llm_provider.generate(llm_request)
        parsed_output = parse_llm_answer_output(llm_response)
        validation = validate_and_hydrate_citations(parsed_output.citations, context)
        verified_labels = {cit.source_label for cit in validation.verified_citations}
        inline_validation = validate_inline_citations(
            parsed_output.answer,
            verified_labels,
        )

        if validation.rejected_count > 0:
            logger.warning(
                "Rejected %d invalid or unverified structured LLM citation(s).",
                validation.rejected_count,
            )
        if not inline_validation.is_valid:
            logger.warning(
                "Rejected %d invalid or unverified inline LLM citation marker(s).",
                len(inline_validation.invalid_markers),
            )

        final_status: AnswerStatus = parsed_output.status
        final_answer = parsed_output.answer
        final_citations = validation.verified_citations

        missing_inline_citation = (
            final_status in ("answered", "partial")
            and len(inline_validation.referenced_labels) == 0
        )

        # Fail closed when:
        # 1. Any inline citation marker references an unknown, unverified, or
        #    malformed source (structured citations must never validate unrelated
        #    or fabricated inline markers); OR
        # 2. An 'answered' / 'partial' response has zero verified structured
        #    citations OR zero verified inline citation markers.
        if (
            not inline_validation.is_valid
            or (final_status in ("answered", "partial") and not final_citations)
            or missing_inline_citation
        ):
            logger.warning(
                "Downgrading unverified LLM answer (status=%s, verified_citations=%d, "
                "verified_inline_labels=%d, invalid_inline_markers=%d) to insufficient_evidence.",
                final_status,
                len(final_citations),
                len(inline_validation.referenced_labels),
                len(inline_validation.invalid_markers),
            )
            final_status = "insufficient_evidence"
            final_answer = _UNVERIFIED_CITATIONS_ANSWER
            final_citations = ()

        return AnswerGenerationResult(
            question=retrieval_result.query,
            status=final_status,
            answer=final_answer,
            citations=final_citations,
            retrieval_mode=retrieval_result.mode,
            reranked=retrieval_result.reranked,
            rerank_model=retrieval_result.rerank_model,
            context_chunk_count=len(context.sources),
            context_token_count=context.total_tokens,
            retrieved_hits=retrieval_result.hits,
            llm_provider=llm_response.provider,
            llm_model=llm_response.model,
            usage=llm_response.usage,
            rejected_citation_count=validation.rejected_count,
            rejected_inline_citation_count=len(inline_validation.invalid_markers),
        )

    def answer_question(
        self,
        session: Session,
        question: str,
        *,
        top_k: int | None = None,
        document_ids: Sequence[uuid.UUID] | None = None,
        mode: RetrievalMode = "hybrid",
        rerank: bool | None = None,
    ) -> AnswerGenerationResult:
        """Execute end-to-end retrieval followed by grounded LLM answer generation."""
        retrieval_result = self.retrieve_for_question(
            session,
            question,
            top_k=top_k,
            document_ids=document_ids,
            mode=mode,
            rerank=rerank,
        )
        return self.generate_from_retrieval(retrieval_result)
