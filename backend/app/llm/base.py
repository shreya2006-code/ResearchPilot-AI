"""Provider-independent protocol for ResearchPilot AI LLM backends."""

from __future__ import annotations

from typing import Protocol

from app.llm.types import LLMGenerationRequest, LLMGenerationResponse


class LLMProvider(Protocol):
    """Minimal synchronous contract satisfied by Gemini and future LLM providers."""

    @property
    def provider_name(self) -> str:
        """Canonical provider identifier (e.g. 'gemini')."""
        ...

    @property
    def model_name(self) -> str:
        """Configured model identifier (e.g. 'gemini-2.5-flash')."""
        ...

    def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        """Execute a grounded text/structured generation request."""
        ...
