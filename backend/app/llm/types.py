"""Typed, provider-independent DTOs and structured output schemas for LLM calls."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

AnswerStatus = Literal["answered", "partial", "insufficient_evidence"]


class LLMCitationOutput(BaseModel):
    """Structured citation reference emitted by the LLM and verified server-side."""

    model_config = ConfigDict(extra="ignore")

    source_id: str = Field(
        ...,
        description="Context source label assigned by the prompt (e.g. 'S1', 'S2').",
    )
    document_id: str | None = Field(
        default=None,
        description="Optional document UUID copied from the source header for verification.",
    )
    chunk_id: str | None = Field(
        default=None,
        description="Optional chunk UUID copied from the source header for verification.",
    )
    page_numbers: list[int] | None = Field(
        default=None,
        description="Optional 1-based page numbers within the cited passage.",
    )
    quote: str | None = Field(
        default=None,
        description="Optional short supporting phrase from the passage.",
    )

    @field_validator("source_id")
    @classmethod
    def _validate_source_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("source_id must not be blank.")
        return cleaned

    @field_validator("page_numbers", mode="before")
    @classmethod
    def _validate_page_numbers(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, list):
            raise ValueError("page_numbers must be a list of positive integers.")
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError("Each page number must be an integer.")
        return value


class LLMAnswerOutput(BaseModel):
    """Structured grounded answer payload expected from the LLM provider."""

    model_config = ConfigDict(extra="ignore")

    status: AnswerStatus = Field(
        ...,
        description=(
            "'answered' if fully supported by retrieved passages, "
            "'partial' if partially supported, or "
            "'insufficient_evidence' if passages do not answer the question."
        ),
    )
    answer: str = Field(
        ...,
        description=(
            "Grounded answer using inline [S#] citations, separating evidence from "
            "interpretation and explicitly noting conflicts or missing evidence."
        ),
    )
    citations: list[LLMCitationOutput] = Field(
        default_factory=list,
        description="List of cited sources supporting the answer.",
    )

    @field_validator("answer")
    @classmethod
    def _validate_answer(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("answer must not be blank.")
        return cleaned


@dataclass(frozen=True, slots=True)
class LLMUsage:
    """Normalized token usage metrics reported by an LLM provider."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class LLMGenerationRequest:
    """Provider-independent generation request."""

    system_prompt: str
    user_prompt: str
    temperature: float | None = None
    max_output_tokens: int | None = None
    response_schema: type[BaseModel] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.system_prompt, str) or not self.system_prompt.strip():
            raise ValueError("system_prompt must be a non-empty string.")
        if not isinstance(self.user_prompt, str) or not self.user_prompt.strip():
            raise ValueError("user_prompt must be a non-empty string.")
        if self.temperature is not None and (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or not (0.0 <= float(self.temperature) <= 2.0)
        ):
            raise ValueError("temperature must be a finite number in [0.0, 2.0].")
        if self.max_output_tokens is not None and (
            isinstance(self.max_output_tokens, bool)
            or not isinstance(self.max_output_tokens, int)
            or self.max_output_tokens < 1
        ):
            raise ValueError("max_output_tokens must be an integer >= 1.")


@dataclass(frozen=True, slots=True)
class LLMGenerationResponse:
    """Provider-independent generation response."""

    text: str
    provider: str
    model: str
    parsed: Any | None = None
    usage: LLMUsage | None = None
    finish_reason: str | None = None
