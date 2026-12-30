"""Google Gemini LLM provider backed by the official ``google-genai`` SDK."""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable
from typing import Any

from pydantic import SecretStr

from app.llm.exceptions import (
    LLMConfigurationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponseParseError,
    LLMTimeoutError,
)
from app.llm.types import (
    LLMGenerationRequest,
    LLMGenerationResponse,
    LLMUsage,
)

logger = logging.getLogger(__name__)

_MIN_TEMPERATURE = 0.0
_MAX_TEMPERATURE = 2.0
_MIN_MAX_OUTPUT_TOKENS = 1
_MAX_OUTPUT_TOKENS = 8192

# Explicit allowlist of normal completion finish reasons from google-genai 3.12.0.
# Any other finish reason is treated as incomplete, truncated, or blocked.
_ALLOWED_FINISH_REASONS = frozenset(
    {
        "STOP",
        "FINISH_REASON_UNSPECIFIED",
    }
)

_TRUNCATED_OR_MALFORMED_FINISH_REASONS = frozenset(
    {
        "MAX_TOKENS",
        "MALFORMED_RESPONSE",
    }
)

_POLICY_BLOCKED_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
        "MODEL_ARMOR",
    }
)

_AUTH_ERROR_STATUSES = frozenset({"UNAUTHENTICATED", "PERMISSION_DENIED"})
_RATE_LIMIT_STATUSES = frozenset({"RESOURCE_EXHAUSTED"})
_TIMEOUT_STATUSES = frozenset({"DEADLINE_EXCEEDED"})


def _validate_temperature(value: Any, *, field_name: str = "temperature") -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not (_MIN_TEMPERATURE <= float(value) <= _MAX_TEMPERATURE)
    ):
        raise ValueError(
            f"{field_name} must be a finite number in "
            f"[{_MIN_TEMPERATURE}, {_MAX_TEMPERATURE}]."
        )
    return float(value)


def _validate_max_output_tokens(
    value: Any,
    *,
    field_name: str = "max_output_tokens",
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not (_MIN_MAX_OUTPUT_TOKENS <= value <= _MAX_OUTPUT_TOKENS)
    ):
        raise ValueError(
            f"{field_name} must be an integer in "
            f"[{_MIN_MAX_OUTPUT_TOKENS}, {_MAX_OUTPUT_TOKENS}]."
        )
    return value


def _is_timeout_exception(exc: BaseException) -> bool:
    """Detect stdlib, httpx, httpx2, or httpcore timeout exceptions safely."""
    if isinstance(exc, TimeoutError):
        return True
    for cls in type(exc).__mro__:
        if "timeout" in cls.__name__.lower():
            return True
    return False


def _normalize_enum_name(raw_value: Any) -> str | None:
    if raw_value is None:
        return None
    value = getattr(raw_value, "value", None)
    text = str(value if value is not None else raw_value).strip()
    if not text:
        return None
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text.upper()


def _extract_prompt_block_reason(response: Any) -> str | None:
    feedback = getattr(response, "prompt_feedback", None)
    if feedback is None:
        return None
    reason = _normalize_enum_name(getattr(feedback, "block_reason", None))
    if reason in (None, "BLOCKED_REASON_UNSPECIFIED"):
        return None
    return reason


def _extract_finish_reason(response: Any) -> str | None:
    candidates = getattr(response, "candidates", None)
    if not candidates:
        return None
    first = candidates[0]
    return _normalize_enum_name(getattr(first, "finish_reason", None))


def _coerce_non_negative_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _extract_usage(response: Any) -> LLMUsage | None:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return None
    prompt_tokens = _coerce_non_negative_int(getattr(meta, "prompt_token_count", None))
    completion_tokens = _coerce_non_negative_int(
        getattr(meta, "candidates_token_count", None)
    )
    total_tokens = _coerce_non_negative_int(getattr(meta, "total_token_count", None))
    if prompt_tokens is None and completion_tokens is None and total_tokens is None:
        return None
    return LLMUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


class GeminiLLMProvider:
    """Lazy, thread-safe Gemini implementation of :class:`LLMProvider`.

    - Never hardcodes or logs API keys; accepts ``SecretStr | None``.
    - Defers importing ``google.genai`` and creating the SDK client until the
      first ``generate()`` call so startup and offline tests incur zero network
      or credential overhead.
    - Converts ``timeout_seconds`` to milliseconds for ``HttpOptions(timeout=...)``.
    - Supports explicit, concurrency-safe ``close()`` shutdown that waits for
      in-flight ``generate()`` calls to finish before closing the SDK client.
    """

    def __init__(
        self,
        *,
        api_key: SecretStr | None,
        model_name: str = "gemini-2.5-flash",
        temperature: float = 0.1,
        max_output_tokens: int = 1024,
        timeout_seconds: float = 30.0,
        client_factory: Callable[[str, int], Any] | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        validated_temperature = _validate_temperature(temperature)
        validated_max_output_tokens = _validate_max_output_tokens(max_output_tokens)
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or float(timeout_seconds) <= 0.0
        ):
            raise ValueError("timeout_seconds must be a finite number > 0.")

        self._api_key = api_key
        self._model_name = model_name.strip()
        self._temperature = validated_temperature
        self._max_output_tokens = validated_max_output_tokens
        self._timeout_seconds = float(timeout_seconds)
        self._timeout_ms = max(1, int(round(self._timeout_seconds * 1000)))
        self._client_factory = client_factory
        self._client: Any | None = None
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._active_requests = 0
        self._closed = False

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def timeout_ms(self) -> int:
        return self._timeout_ms

    @property
    def is_initialized(self) -> bool:
        with self._lock:
            return self._client is not None

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def __enter__(self) -> GeminiLLMProvider:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying Gemini SDK client safely after in-flight calls finish.

        Idempotent and thread-safe: marks the provider closed so no new requests
        start, waits for any active ``generate()`` calls to complete, then invokes
        ``client.close()`` outside the internal lock.
        """
        with self._condition:
            self._closed = True
            while self._active_requests > 0:
                self._condition.wait()
            client = self._client
            self._client = None

        if client is not None:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception as exc:
                    logger.warning(
                        "Failed to close Gemini client cleanly (%s).",
                        type(exc).__name__,
                    )

    def _resolve_api_key(self) -> str:
        if self._api_key is None:
            raise LLMConfigurationError(
                "Gemini API key is not configured. Set GEMINI_API_KEY in the environment."
            )
        secret_value = self._api_key.get_secret_value().strip()
        if not secret_value:
            raise LLMConfigurationError(
                "Gemini API key is not configured. Set GEMINI_API_KEY in the environment."
            )
        return secret_value

    def _acquire_client_for_request(self) -> Any:
        with self._condition:
            if self._closed:
                raise LLMProviderError("Gemini LLM provider has been closed.")

            if self._client is None:
                api_key_value = self._resolve_api_key()
                try:
                    if self._client_factory is not None:
                        client = self._client_factory(api_key_value, self._timeout_ms)
                    else:
                        from google import genai
                        from google.genai import types

                        client = genai.Client(
                            api_key=api_key_value,
                            http_options=types.HttpOptions(timeout=self._timeout_ms),
                        )
                except LLMConfigurationError:
                    raise
                except Exception as exc:
                    logger.error(
                        "Failed to initialize Gemini client (%s).",
                        type(exc).__name__,
                    )
                    raise LLMConfigurationError(
                        "Failed to initialize the Gemini LLM client."
                    ) from exc

                if client is None or not hasattr(client, "models"):
                    raise LLMConfigurationError(
                        "Initialized Gemini client does not expose a models interface."
                    )
                self._client = client

            self._active_requests += 1
            return self._client

    def _release_request(self) -> None:
        with self._condition:
            self._active_requests -= 1
            if self._active_requests == 0:
                self._condition.notify_all()

    def _resolve_request_options(
        self,
        request: LLMGenerationRequest,
    ) -> tuple[str, str, float, int]:
        if not isinstance(request.system_prompt, str) or not request.system_prompt.strip():
            raise ValueError("system_prompt must be a non-empty string.")
        if not isinstance(request.user_prompt, str) or not request.user_prompt.strip():
            raise ValueError("user_prompt must be a non-empty string.")

        temperature = (
            _validate_temperature(request.temperature, field_name="temperature")
            if request.temperature is not None
            else self._temperature
        )
        max_output_tokens = (
            _validate_max_output_tokens(
                request.max_output_tokens,
                field_name="max_output_tokens",
            )
            if request.max_output_tokens is not None
            else self._max_output_tokens
        )
        return (
            request.system_prompt,
            request.user_prompt,
            temperature,
            max_output_tokens,
        )

    def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        """Invoke Gemini ``models.generate_content`` with structured output and timeout."""
        system_prompt, user_prompt, temperature, max_output_tokens = (
            self._resolve_request_options(request)
        )

        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        if request.response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = request.response_schema

        client = self._acquire_client_for_request()
        try:
            config_arg: Any = config_kwargs
            if self._client_factory is None:
                from google.genai import types

                config_arg = types.GenerateContentConfig(**config_kwargs)

            try:
                raw_response = client.models.generate_content(
                    model=self._model_name,
                    contents=user_prompt,
                    config=config_arg,
                )
            except Exception as exc:
                self._raise_mapped_provider_error(exc)
        finally:
            self._release_request()

        return self._normalize_response(raw_response, request=request)

    def _normalize_response(
        self,
        raw_response: Any,
        *,
        request: LLMGenerationRequest,
    ) -> LLMGenerationResponse:
        if raw_response is None:
            raise LLMProviderError("Gemini API returned an empty response.")

        prompt_block_reason = _extract_prompt_block_reason(raw_response)
        if prompt_block_reason is not None:
            logger.warning(
                "Gemini API blocked prompt (%s).",
                prompt_block_reason,
            )
            raise LLMProviderError(
                "Gemini API could not generate a response due to content policy or safety filters."
            )

        candidates = getattr(raw_response, "candidates", None)
        if candidates is not None:
            if not isinstance(candidates, (list, tuple)) or len(candidates) == 0:
                raise LLMProviderError("Gemini API returned no candidate responses.")

        finish_reason = _extract_finish_reason(raw_response)
        if finish_reason is not None and finish_reason not in _ALLOWED_FINISH_REASONS:
            if finish_reason in _POLICY_BLOCKED_FINISH_REASONS:
                logger.warning(
                    "Gemini API response blocked (finish_reason=%s).",
                    finish_reason,
                )
                raise LLMProviderError(
                    "Gemini API could not generate a response due to content policy or safety filters."
                )
            if finish_reason in _TRUNCATED_OR_MALFORMED_FINISH_REASONS:
                logger.warning(
                    "Gemini API response incomplete (finish_reason=%s).",
                    finish_reason,
                )
                raise LLMResponseParseError(
                    "Gemini API response was truncated or malformed before completion."
                )
            logger.warning(
                "Gemini API returned unexpected finish_reason=%s.",
                finish_reason,
            )
            raise LLMProviderError(
                "Gemini API terminated generation without a normal completion status."
            )

        raw_parsed = getattr(raw_response, "parsed", None)
        validated_parsed: Any | None = None
        if request.response_schema is not None and isinstance(
            raw_parsed, request.response_schema
        ):
            validated_parsed = raw_parsed

        text = getattr(raw_response, "text", None)
        if not isinstance(text, str) or not text.strip():
            if validated_parsed is not None and hasattr(
                validated_parsed, "model_dump_json"
            ):
                text = validated_parsed.model_dump_json()
            else:
                text = None

        if not isinstance(text, str) or not text.strip():
            raise LLMProviderError("Gemini API returned no text content.")

        return LLMGenerationResponse(
            text=text.strip(),
            provider=self.provider_name,
            model=self._model_name,
            parsed=validated_parsed,
            usage=_extract_usage(raw_response),
            finish_reason=finish_reason,
        )

    @staticmethod
    def _raise_mapped_provider_error(exc: Exception) -> None:
        if isinstance(
            exc,
            (
                LLMConfigurationError,
                LLMTimeoutError,
                LLMRateLimitError,
                LLMProviderError,
                LLMResponseParseError,
            ),
        ):
            raise exc

        if _is_timeout_exception(exc):
            logger.warning("Gemini API request timed out (%s).", type(exc).__name__)
            raise LLMTimeoutError("Gemini API request timed out.") from exc

        # Map concrete google-genai 3.12.0 SDK error classes without ever logging
        # raw upstream payloads, response details, or API keys.
        try:
            from google.genai import errors as genai_errors
        except Exception:  # pragma: no cover - defensive when SDK is absent
            genai_errors = None

        if genai_errors is not None:
            if isinstance(exc, genai_errors.UnknownApiResponseError):
                logger.warning(
                    "Gemini API returned an unexpected payload (%s).",
                    type(exc).__name__,
                )
                raise LLMResponseParseError(
                    "Gemini API returned an unexpected response format."
                ) from exc
            if isinstance(exc, genai_errors.ContinuationInterruptedError):
                logger.warning(
                    "Gemini API generation interrupted (%s).",
                    type(exc).__name__,
                )
                raise LLMProviderError(
                    "Gemini API generation was interrupted before completion."
                ) from exc

        raw_code = getattr(exc, "code", None)
        status_code = (
            raw_code
            if isinstance(raw_code, int) and not isinstance(raw_code, bool)
            else None
        )
        raw_status = getattr(exc, "status", None)
        status_text = (
            raw_status.strip().upper()
            if isinstance(raw_status, str) and raw_status.strip()
            else None
        )

        if status_code in (401, 403) or status_text in _AUTH_ERROR_STATUSES:
            logger.error(
                "Gemini API authentication failed (%s, code=%s).",
                type(exc).__name__,
                status_code,
            )
            raise LLMConfigurationError(
                "Gemini API authentication failed. Verify the configured API key."
            ) from exc
        if status_code == 429 or status_text in _RATE_LIMIT_STATUSES:
            logger.warning(
                "Gemini API rate limit exceeded (%s, code=%s).",
                type(exc).__name__,
                status_code,
            )
            raise LLMRateLimitError(
                "Gemini API rate limit exceeded. Please retry later."
            ) from exc
        if status_code in (408, 504) or status_text in _TIMEOUT_STATUSES:
            logger.warning(
                "Gemini API gateway timeout (%s, code=%s).",
                type(exc).__name__,
                status_code,
            )
            raise LLMTimeoutError("Gemini API request timed out.") from exc

        logger.error(
            "Gemini API generation failed (%s, code=%s).",
            type(exc).__name__,
            status_code,
        )
        raise LLMProviderError("Failed to generate answer from Gemini API.") from exc

    def __repr__(self) -> str:
        return (
            f"GeminiLLMProvider(model_name={self._model_name!r}, "
            f"configured={self._api_key is not None}, "
            f"timeout_ms={self._timeout_ms}, "
            f"closed={self._closed})"
        )
