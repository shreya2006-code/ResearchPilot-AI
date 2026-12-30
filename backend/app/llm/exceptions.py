"""Provider-independent exceptions for the LLM answer-generation layer."""

from __future__ import annotations


class LLMError(Exception):
    """Base exception for safe, sanitized LLM integration errors."""


class LLMConfigurationError(LLMError):
    """Raised when LLM credentials or provider configuration are missing or invalid."""


class LLMTimeoutError(LLMError):
    """Raised when an upstream LLM provider call times out."""


class LLMRateLimitError(LLMError):
    """Raised when an upstream LLM provider rejects a request due to rate limiting."""


class LLMProviderError(LLMError):
    """Raised when an upstream LLM provider fails, blocks, or returns an empty response."""


class LLMResponseParseError(LLMError):
    """Raised when an LLM returns malformed, truncated, or schema-invalid output."""
