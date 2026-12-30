"""Offline unit tests for GeminiLLMProvider and shared LLM model registry."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.llm.exceptions import (
    LLMConfigurationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponseParseError,
    LLMTimeoutError,
)
from app.llm.gemini import GeminiLLMProvider
from app.llm.types import LLMAnswerOutput, LLMGenerationRequest
from app.services.model_registry import (
    _llm_providers,
    clear_model_registry,
    close_shared_llm_providers,
    get_shared_llm_provider,
)


class _FakeAPIError(Exception):
    def __init__(self, code: int, message: str = "upstream error") -> None:
        self.code = code
        super().__init__(message)


class _FakeReadTimeout(Exception):
    pass


class _FakeGeminiClient:
    def __init__(
        self,
        *,
        response: Any = None,
        error: Exception | None = None,
    ) -> None:
        self._response = response
        self._error = error
        self.calls: list[dict[str, Any]] = []
        self.models = self

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._error is not None:
            raise self._error
        return self._response


def _sample_request() -> LLMGenerationRequest:
    return LLMGenerationRequest(
        system_prompt="You are a scientific assistant.",
        user_prompt="Summarize [S1].",
        response_schema=LLMAnswerOutput,
    )


def test_gemini_provider_constructor_validation_and_secret_masking() -> None:
    secret_val = "test-placeholder-gemini-secret-value"
    provider = GeminiLLMProvider(
        api_key=SecretStr(secret_val),
        model_name="  gemini-2.5-flash  ",
        temperature=0.2,
        max_output_tokens=512,
        timeout_seconds=12.5,
    )
    assert provider.provider_name == "gemini"
    assert provider.model_name == "gemini-2.5-flash"
    assert provider.timeout_ms == 12500
    assert provider.is_initialized is False
    assert secret_val not in repr(provider)

    with pytest.raises(ValueError, match="model_name"):
        GeminiLLMProvider(api_key=None, model_name="   ")
    with pytest.raises(ValueError, match="temperature"):
        GeminiLLMProvider(api_key=None, temperature=-0.1)
    with pytest.raises(ValueError, match="temperature"):
        GeminiLLMProvider(api_key=None, temperature=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_output_tokens"):
        GeminiLLMProvider(api_key=None, max_output_tokens=0)
    with pytest.raises(ValueError, match="timeout_seconds"):
        GeminiLLMProvider(api_key=None, timeout_seconds=0.0)


def test_gemini_provider_missing_or_blank_api_key_raises_configuration_error() -> None:
    for bad_key in (None, SecretStr(""), SecretStr("   ")):
        provider = GeminiLLMProvider(api_key=bad_key)
        with pytest.raises(LLMConfigurationError, match="GEMINI_API_KEY"):
            provider.generate(_sample_request())
        assert provider.is_initialized is False


def test_gemini_provider_lazy_thread_safe_init_and_successful_generation() -> None:
    init_calls: list[tuple[str, int]] = []
    init_lock = threading.Lock()
    parsed_payload = LLMAnswerOutput(
        status="answered",
        answer="Attention scales quadratically [S1].",
        citations=[],
    )
    fake_raw_response = SimpleNamespace(
        text=parsed_payload.model_dump_json(),
        parsed=parsed_payload,
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(value="STOP"))],
        usage_metadata=SimpleNamespace(
            prompt_token_count=120,
            candidates_token_count=40,
            total_token_count=160,
        ),
    )
    fake_client = _FakeGeminiClient(response=fake_raw_response)

    def factory(api_key: str, timeout_ms: int) -> _FakeGeminiClient:
        time.sleep(0.02)
        with init_lock:
            init_calls.append((api_key, timeout_ms))
        return fake_client

    provider = GeminiLLMProvider(
        api_key=SecretStr("placeholder-key-abc"),
        model_name="gemini-2.5-flash",
        temperature=0.1,
        max_output_tokens=1024,
        timeout_seconds=15.0,
        client_factory=factory,
    )
    assert provider.is_initialized is False

    with ThreadPoolExecutor(max_workers=6) as pool:
        responses = list(pool.map(lambda _: provider.generate(_sample_request()), range(10)))

    assert len(init_calls) == 1
    assert init_calls[0] == ("placeholder-key-abc", 15000)
    assert provider.is_initialized is True

    first = responses[0]
    assert first.provider == "gemini"
    assert first.model == "gemini-2.5-flash"
    assert first.parsed == parsed_payload
    assert first.finish_reason == "STOP"
    assert first.usage is not None
    assert first.usage.prompt_tokens == 120
    assert first.usage.completion_tokens == 40
    assert first.usage.total_tokens == 160

    sent_config = fake_client.calls[0]["config"]
    assert sent_config["system_instruction"] == "You are a scientific assistant."
    assert sent_config["temperature"] == 0.1
    assert sent_config["max_output_tokens"] == 1024
    assert sent_config["response_mime_type"] == "application/json"
    assert sent_config["response_schema"] is LLMAnswerOutput


@pytest.mark.parametrize(
    "raised_error, expected_exception",
    [
        (TimeoutError("socket timed out"), LLMTimeoutError),
        (_FakeReadTimeout("httpx read timeout"), LLMTimeoutError),
        (_FakeAPIError(408, "request timeout"), LLMTimeoutError),
        (_FakeAPIError(504, "gateway timeout"), LLMTimeoutError),
        (_FakeAPIError(429, "quota exceeded"), LLMRateLimitError),
        (_FakeAPIError(401, "invalid api key placeholder-secret"), LLMConfigurationError),
        (_FakeAPIError(403, "forbidden"), LLMConfigurationError),
        (_FakeAPIError(500, "internal backend error"), LLMProviderError),
        (RuntimeError("unexpected transport failure"), LLMProviderError),
    ],
)
def test_gemini_provider_maps_errors_safely_without_leaking_secrets(
    raised_error: Exception,
    expected_exception: type[Exception],
) -> None:
    secret_val = "placeholder-secret"
    fake_client = _FakeGeminiClient(error=raised_error)
    provider = GeminiLLMProvider(
        api_key=SecretStr(secret_val),
        client_factory=lambda _k, _t: fake_client,
    )

    with pytest.raises(expected_exception) as exc_info:
        provider.generate(_sample_request())

    assert secret_val not in str(exc_info.value)


def test_gemini_provider_handles_blocked_empty_and_truncated_responses() -> None:
    # 1. Safety-blocked response
    blocked_client = _FakeGeminiClient(
        response=SimpleNamespace(
            text="",
            parsed=None,
            candidates=[SimpleNamespace(finish_reason="SAFETY")],
            usage_metadata=None,
        )
    )
    provider_blocked = GeminiLLMProvider(
        api_key=SecretStr("key"),
        client_factory=lambda _k, _t: blocked_client,
    )
    with pytest.raises(LLMProviderError, match="safety"):
        provider_blocked.generate(_sample_request())

    # 2. Empty MAX_TOKENS truncation
    truncated_client = _FakeGeminiClient(
        response=SimpleNamespace(
            text="",
            parsed=None,
            candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
            usage_metadata=None,
        )
    )
    provider_trunc = GeminiLLMProvider(
        api_key=SecretStr("key"),
        client_factory=lambda _k, _t: truncated_client,
    )
    with pytest.raises(LLMResponseParseError, match="truncated"):
        provider_trunc.generate(_sample_request())

    # 3. None response
    none_client = _FakeGeminiClient(response=None)
    provider_none = GeminiLLMProvider(
        api_key=SecretStr("key"),
        client_factory=lambda _k, _t: none_client,
    )
    with pytest.raises(LLMProviderError, match="empty"):
        provider_none.generate(_sample_request())


def test_shared_llm_provider_registry_caches_lazily_and_hashes_secret_key() -> None:
    clear_model_registry()
    raw_secret = "do-not-store-raw-secret-in-cache-key"
    try:
        settings = Settings(_env_file=None, gemini_api_key=raw_secret)
        with ThreadPoolExecutor(max_workers=8) as pool:
            instances = list(
                pool.map(lambda _: get_shared_llm_provider(settings), range(16))
            )

        assert len({id(p) for p in instances}) == 1
        assert instances[0].provider_name == "gemini"
        assert instances[0].model_name == "gemini-2.5-flash"
        assert instances[0].is_initialized is False  # type: ignore[attr-defined]

        # Raw secret must NEVER appear inside the registry's cache keys
        assert all(raw_secret not in str(cache_key) for cache_key in _llm_providers)

        clear_model_registry()
        assert get_shared_llm_provider(settings) is not instances[0]
    finally:
        clear_model_registry()


def test_gemini_provider_validates_request_overrides_before_client_or_sdk_call() -> None:
    factory_called = False

    def factory(_key: str, _timeout_ms: int) -> Any:
        nonlocal factory_called
        factory_called = True
        return _FakeGeminiClient(
            response=SimpleNamespace(
                text='{"status":"answered","answer":"ok [S1]","citations":[]}',
                parsed=None,
                candidates=[SimpleNamespace(finish_reason="STOP")],
                usage_metadata=None,
            )
        )

    provider = GeminiLLMProvider(
        api_key=SecretStr("placeholder-key"),
        client_factory=factory,
    )

    # 1. LLMGenerationRequest itself rejects invalid overrides
    for bad_temp in (True, False, -0.01, 2.01, float("nan"), float("inf"), float("-inf"), "0.5"):
        with pytest.raises(ValueError, match="temperature"):
            LLMGenerationRequest(
                system_prompt="sys",
                user_prompt="usr",
                temperature=bad_temp,  # type: ignore[arg-type]
            )
    for bad_tokens in (True, False, 0, -10, 1.5, "100"):
        with pytest.raises(ValueError, match="max_output_tokens"):
            LLMGenerationRequest(
                system_prompt="sys",
                user_prompt="usr",
                max_output_tokens=bad_tokens,  # type: ignore[arg-type]
            )

    # 2. Provider rejects > 8192 max_output_tokens on a valid LLMGenerationRequest
    #    and also rejects duck-typed/bypassed invalid overrides BEFORE calling client_factory
    with pytest.raises(ValueError, match="max_output_tokens"):
        provider.generate(
            LLMGenerationRequest(
                system_prompt="sys",
                user_prompt="usr",
                max_output_tokens=8193,
            )
        )
    assert factory_called is False

    for bad_duck_request in (
        SimpleNamespace(
            system_prompt="sys",
            user_prompt="usr",
            temperature=True,
            max_output_tokens=None,
            response_schema=None,
        ),
        SimpleNamespace(
            system_prompt="sys",
            user_prompt="usr",
            temperature=float("nan"),
            max_output_tokens=None,
            response_schema=None,
        ),
        SimpleNamespace(
            system_prompt="sys",
            user_prompt="usr",
            temperature=float("inf"),
            max_output_tokens=None,
            response_schema=None,
        ),
        SimpleNamespace(
            system_prompt="sys",
            user_prompt="usr",
            temperature=2.5,
            max_output_tokens=None,
            response_schema=None,
        ),
        SimpleNamespace(
            system_prompt="sys",
            user_prompt="usr",
            temperature=None,
            max_output_tokens=True,
            response_schema=None,
        ),
        SimpleNamespace(
            system_prompt="sys",
            user_prompt="usr",
            temperature=None,
            max_output_tokens=0,
            response_schema=None,
        ),
        SimpleNamespace(
            system_prompt="sys",
            user_prompt="usr",
            temperature=None,
            max_output_tokens=9000,
            response_schema=None,
        ),
    ):
        with pytest.raises(ValueError):
            provider.generate(bad_duck_request)  # type: ignore[arg-type]
    assert factory_called is False

    # 3. Valid request-level overrides are forwarded accurately
    resp = provider.generate(
        LLMGenerationRequest(
            system_prompt="sys",
            user_prompt="usr",
            temperature=0.75,
            max_output_tokens=2048,
        )
    )
    assert factory_called is True
    assert resp.text == '{"status":"answered","answer":"ok [S1]","citations":[]}'

    # Constructor also rejects max_output_tokens > 8192 and non-finite temperature
    with pytest.raises(ValueError, match="max_output_tokens"):
        GeminiLLMProvider(api_key=None, max_output_tokens=8193)
    with pytest.raises(ValueError, match="temperature"):
        GeminiLLMProvider(api_key=None, temperature=float("nan"))


def test_gemini_provider_maps_real_google_genai_sdk_errors_without_logging_payloads(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from google.genai import errors as genai_errors

    secret_token = "sensitive-upstream-detail-secret-999"
    cases: list[tuple[Exception, type[Exception]]] = [
        (
            genai_errors.ClientError(
                401,
                {"error": {"message": f"bad key {secret_token}", "status": "UNAUTHENTICATED"}},
            ),
            LLMConfigurationError,
        ),
        (
            genai_errors.ClientError(
                403,
                {"error": {"message": f"denied {secret_token}", "status": "PERMISSION_DENIED"}},
            ),
            LLMConfigurationError,
        ),
        (
            genai_errors.ClientError(
                429,
                {"error": {"message": f"quota {secret_token}", "status": "RESOURCE_EXHAUSTED"}},
            ),
            LLMRateLimitError,
        ),
        (
            genai_errors.ServerError(
                504,
                {"error": {"message": f"deadline {secret_token}", "status": "DEADLINE_EXCEEDED"}},
            ),
            LLMTimeoutError,
        ),
        (
            genai_errors.ServerError(
                503,
                {"error": {"message": f"backend down {secret_token}", "status": "UNAVAILABLE"}},
            ),
            LLMProviderError,
        ),
        (
            genai_errors.UnknownApiResponseError(f"garbled payload {secret_token}"),
            LLMResponseParseError,
        ),
        (
            genai_errors.ContinuationInterruptedError(f"stream cut {secret_token}"),
            LLMProviderError,
        ),
    ]

    with caplog.at_level("WARNING", logger="app.llm.gemini"):
        for sdk_exc, expected_exc in cases:
            fake_client = _FakeGeminiClient(error=sdk_exc)
            provider = GeminiLLMProvider(
                api_key=SecretStr(secret_token),
                client_factory=lambda _k, _t, c=fake_client: c,
            )
            with pytest.raises(expected_exc) as exc_info:
                provider.generate(_sample_request())
            assert secret_token not in str(exc_info.value)

    assert secret_token not in caplog.text


def test_gemini_provider_rejects_incomplete_blocked_and_unexpected_responses() -> None:
    # 1. MAX_TOKENS even WITH non-empty partial text must be rejected as truncated
    partial_max_tokens = _FakeGeminiClient(
        response=SimpleNamespace(
            text='{"status":"answered","answer":"truncated mid-sen',
            parsed=None,
            candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
            usage_metadata=None,
        )
    )
    with pytest.raises(LLMResponseParseError, match="truncated"):
        GeminiLLMProvider(
            api_key=SecretStr("key"),
            client_factory=lambda _k, _t: partial_max_tokens,
        ).generate(_sample_request())

    # 2. Prompt-level block_reason rejected even if text looks non-empty
    prompt_blocked = _FakeGeminiClient(
        response=SimpleNamespace(
            text='{"status":"answered","answer":"should reject","citations":[]}',
            parsed=None,
            prompt_feedback=SimpleNamespace(block_reason="JAILBREAK"),
            candidates=[SimpleNamespace(finish_reason="STOP")],
            usage_metadata=None,
        )
    )
    with pytest.raises(LLMProviderError, match="safety"):
        GeminiLLMProvider(
            api_key=SecretStr("key"),
            client_factory=lambda _k, _t: prompt_blocked,
        ).generate(_sample_request())

    # 3. Empty candidates list rejected
    no_candidates = _FakeGeminiClient(
        response=SimpleNamespace(
            text='{"status":"answered","answer":"x","citations":[]}',
            parsed=None,
            candidates=[],
            usage_metadata=None,
        )
    )
    with pytest.raises(LLMProviderError, match="candidate"):
        GeminiLLMProvider(
            api_key=SecretStr("key"),
            client_factory=lambda _k, _t: no_candidates,
        ).generate(_sample_request())

    # 4. Unexpected finish_reason (e.g., OTHER / LANGUAGE) rejected
    other_finish = _FakeGeminiClient(
        response=SimpleNamespace(
            text='{"status":"answered","answer":"x","citations":[]}',
            parsed=None,
            candidates=[SimpleNamespace(finish_reason="OTHER")],
            usage_metadata=None,
        )
    )
    with pytest.raises(LLMProviderError, match="normal completion"):
        GeminiLLMProvider(
            api_key=SecretStr("key"),
            client_factory=lambda _k, _t: other_finish,
        ).generate(_sample_request())

    # 5. Non-schema parsed object with blank text must NOT be stringified via str(parsed)
    wrong_parsed = _FakeGeminiClient(
        response=SimpleNamespace(
            text="",
            parsed={"unexpected": "dict"},
            candidates=[SimpleNamespace(finish_reason="STOP")],
            usage_metadata=None,
        )
    )
    with pytest.raises(LLMProviderError, match="no text"):
        GeminiLLMProvider(
            api_key=SecretStr("key"),
            client_factory=lambda _k, _t: wrong_parsed,
        ).generate(_sample_request())


def test_gemini_provider_close_waits_for_inflight_requests_and_blocks_post_close() -> None:
    started = threading.Event()
    release = threading.Event()
    events: list[str] = []

    class _ClosableFakeClient:
        def __init__(self) -> None:
            self.models = self
            self.close_count = 0

        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            events.append("generate_start")
            started.set()
            assert release.wait(timeout=3.0)
            events.append("generate_end")
            return SimpleNamespace(
                text='{"status":"answered","answer":"done [S1]","citations":[]}',
                parsed=None,
                candidates=[SimpleNamespace(finish_reason="STOP")],
                usage_metadata=None,
            )

        def close(self) -> None:
            events.append("client_closed")
            self.close_count += 1

    fake_client = _ClosableFakeClient()
    provider = GeminiLLMProvider(
        api_key=SecretStr("key"),
        client_factory=lambda _k, _t: fake_client,
    )

    gen_result: list[Any] = []

    def run_generate() -> None:
        gen_result.append(provider.generate(_sample_request()))

    worker = threading.Thread(target=run_generate)
    worker.start()
    assert started.wait(timeout=3.0)

    closer = threading.Thread(target=provider.close)
    closer.start()
    # Give closer a brief window to mark closed and wait on active request
    time.sleep(0.05)
    assert fake_client.close_count == 0
    assert provider.is_closed is True

    # New request attempted after close() started must be rejected immediately
    with pytest.raises(LLMProviderError, match="closed"):
        provider.generate(_sample_request())

    # Allow in-flight request to finish; close() should then close client cleanly
    release.set()
    worker.join(timeout=3.0)
    closer.join(timeout=3.0)

    assert len(gen_result) == 1
    assert fake_client.close_count == 1
    assert events == ["generate_start", "generate_end", "client_closed"]
    assert provider.is_initialized is False

    # Idempotent second close() does not call client.close() again
    provider.close()
    assert fake_client.close_count == 1


def test_registry_close_and_clear_close_cached_llm_providers() -> None:
    clear_model_registry()
    closed_flags: list[bool] = []

    class _ClosableClient:
        def __init__(self) -> None:
            self.models = self

        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            return SimpleNamespace(
                text='{"status":"answered","answer":"ok","citations":[]}',
                parsed=None,
                candidates=[SimpleNamespace(finish_reason="STOP")],
                usage_metadata=None,
            )

        def close(self) -> None:
            closed_flags.append(True)

    try:
        provider = GeminiLLMProvider(
            api_key=SecretStr("key"),
            client_factory=lambda _k, _t: _ClosableClient(),
        )
        provider.generate(_sample_request())
        _llm_providers[("gemini", "test", 0.1, 1024, 30.0, None)] = provider

        close_shared_llm_providers()
        assert closed_flags == [True]
        assert provider.is_closed is True
        assert len(_llm_providers) == 0
    finally:
        clear_model_registry()


def test_registry_shutdown_isolates_provider_close_failures_without_leaking_messages(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clear_model_registry()
    secret_msg = "super-secret-shutdown-payload-999"
    second_closed = False

    class _FailingProvider:
        def close(self) -> None:
            raise RuntimeError(f"failed closing socket with {secret_msg}")

    class _HealthyProvider:
        def close(self) -> None:
            nonlocal second_closed
            second_closed = True

    try:
        _llm_providers[("custom", "bad", 0.1, 100, 10.0, None)] = _FailingProvider()  # type: ignore[assignment]
        _llm_providers[("custom", "good", 0.1, 100, 10.0, None)] = _HealthyProvider()  # type: ignore[assignment]

        with caplog.at_level("WARNING", logger="app.services.model_registry"):
            close_shared_llm_providers()

        assert second_closed is True
        assert len(_llm_providers) == 0
        assert "_FailingProvider" in caplog.text
        assert "RuntimeError" in caplog.text
        assert secret_msg not in caplog.text
    finally:
        clear_model_registry()


def test_fastapi_lifespan_still_disposes_engine_when_provider_shutdown_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    import app.main as main_module

    disposed = False

    def failing_close() -> None:
        raise RuntimeError("simulated provider shutdown failure")

    def tracking_dispose() -> None:
        nonlocal disposed
        disposed = True

    monkeypatch.setattr(main_module, "close_shared_llm_providers", failing_close)
    monkeypatch.setattr(main_module, "dispose_engine", tracking_dispose)

    test_app = main_module.create_app()
    with pytest.raises(RuntimeError, match="simulated provider shutdown failure"):
        with TestClient(test_app):
            pass

    assert disposed is True
