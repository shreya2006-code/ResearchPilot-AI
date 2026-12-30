"""Provider-independent LLM abstractions and Gemini backend for ResearchPilot AI."""

from app.llm.base import LLMProvider
from app.llm.exceptions import (
    LLMConfigurationError,
    LLMError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponseParseError,
    LLMTimeoutError,
)
from app.llm.gemini import GeminiLLMProvider
from app.llm.types import (
    AnswerStatus,
    LLMAnswerOutput,
    LLMCitationOutput,
    LLMGenerationRequest,
    LLMGenerationResponse,
    LLMUsage,
)

__all__ = [
    "AnswerStatus",
    "GeminiLLMProvider",
    "LLMAnswerOutput",
    "LLMCitationOutput",
    "LLMConfigurationError",
    "LLMError",
    "LLMGenerationRequest",
    "LLMGenerationResponse",
    "LLMProvider",
    "LLMProviderError",
    "LLMRateLimitError",
    "LLMResponseParseError",
    "LLMTimeoutError",
    "LLMUsage",
]
