"""Unit tests for Day 6 Milestone 1: LLM and QA configuration settings."""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from app.core.config import Settings


def test_llm_and_qa_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LLM_PROVIDER",
        "GEMINI_API_KEY",
        "LLM_MODEL",
        "LLM_TEMPERATURE",
        "LLM_MAX_OUTPUT_TOKENS",
        "LLM_TIMEOUT_SECONDS",
        "QA_DEFAULT_TOP_K",
        "QA_MAX_CONTEXT_CHUNKS",
        "QA_MAX_CONTEXT_TOKENS",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None)

    assert settings.llm_provider == "gemini"
    assert settings.gemini_api_key is None
    assert settings.llm_model == "gemini-2.5-flash"
    assert settings.llm_temperature == 0.1
    assert settings.llm_max_output_tokens == 1024
    assert settings.llm_timeout_seconds == 30.0
    assert settings.qa_default_top_k == 8
    assert settings.qa_max_context_chunks == 8
    assert settings.qa_max_context_tokens == 3000


def test_llm_and_qa_settings_load_from_environment_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy_secret = "test-gemini-placeholder-key-987654"
    monkeypatch.setenv("LLM_PROVIDER", "  GEMINI  ")
    monkeypatch.setenv("GEMINI_API_KEY", f"  {dummy_secret}  ")
    monkeypatch.setenv("LLM_MODEL", "  gemini-2.5-pro  ")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.25")
    monkeypatch.setenv("LLM_MAX_OUTPUT_TOKENS", "2048")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "45.5")
    monkeypatch.setenv("QA_DEFAULT_TOP_K", "6")
    monkeypatch.setenv("QA_MAX_CONTEXT_CHUNKS", "12")
    monkeypatch.setenv("QA_MAX_CONTEXT_TOKENS", "6000")

    settings = Settings(_env_file=None)

    assert settings.llm_provider == "gemini"
    assert isinstance(settings.gemini_api_key, SecretStr)
    assert settings.gemini_api_key.get_secret_value() == dummy_secret
    assert settings.llm_model == "gemini-2.5-pro"
    assert settings.llm_temperature == 0.25
    assert settings.llm_max_output_tokens == 2048
    assert settings.llm_timeout_seconds == 45.5
    assert settings.qa_default_top_k == 6
    assert settings.qa_max_context_chunks == 12
    assert settings.qa_max_context_tokens == 6000


def test_llm_and_qa_settings_accept_exact_validation_boundaries() -> None:
    lower = Settings(
        _env_file=None,
        llm_temperature=0.0,
        llm_max_output_tokens=64,
        llm_timeout_seconds=0.1,
        qa_default_top_k=1,
        qa_max_context_chunks=1,
        qa_max_context_tokens=256,
    )
    assert lower.llm_temperature == 0.0
    assert lower.llm_max_output_tokens == 64
    assert lower.llm_timeout_seconds == 0.1
    assert lower.qa_default_top_k == 1
    assert lower.qa_max_context_chunks == 1
    assert lower.qa_max_context_tokens == 256

    upper = Settings(
        _env_file=None,
        llm_temperature=2.0,
        llm_max_output_tokens=8192,
        llm_timeout_seconds=120.0,
        qa_default_top_k=50,
        qa_max_context_chunks=50,
        qa_max_context_tokens=32000,
    )
    assert upper.llm_temperature == 2.0
    assert upper.llm_max_output_tokens == 8192
    assert upper.llm_timeout_seconds == 120.0
    assert upper.qa_default_top_k == 50
    assert upper.qa_max_context_chunks == 50
    assert upper.qa_max_context_tokens == 32000


def test_blank_gemini_api_key_normalizes_to_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    settings_ws = Settings(_env_file=None)
    assert settings_ws.gemini_api_key is None

    settings_empty = Settings(_env_file=None, gemini_api_key="")
    assert settings_empty.gemini_api_key is None

    settings_secret_ws = Settings(_env_file=None, gemini_api_key=SecretStr("   "))
    assert settings_secret_ws.gemini_api_key is None


@pytest.mark.parametrize(
    "invalid_kwargs",
    [
        {"llm_provider": "openai"},
        {"llm_provider": ""},
        {"llm_model": ""},
        {"llm_model": "   "},
        {"llm_temperature": -0.01},
        {"llm_temperature": 2.01},
        {"llm_temperature": float("nan")},
        {"llm_temperature": float("inf")},
        {"llm_max_output_tokens": 63},
        {"llm_max_output_tokens": 8193},
        {"llm_timeout_seconds": 0.0},
        {"llm_timeout_seconds": -5.0},
        {"llm_timeout_seconds": 120.1},
        {"llm_timeout_seconds": float("nan")},
        {"llm_timeout_seconds": float("inf")},
        {"qa_default_top_k": 0},
        {"qa_default_top_k": 51, "retrieval_max_top_k": 50},
        {
            "reranker_enabled": True,
            "qa_default_top_k": 21,
            "reranker_candidate_limit": 20,
        },
        {"qa_max_context_chunks": 0},
        {"qa_max_context_chunks": 51},
        {"qa_max_context_tokens": 255},
        {"qa_max_context_tokens": 32001},
    ],
)
def test_llm_and_qa_settings_reject_invalid_values(
    invalid_kwargs: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **invalid_kwargs)  # type: ignore[arg-type]


def test_gemini_api_key_is_masked_in_representations_and_validation_errors() -> None:
    secret_value = "SUPER-SECRET-GEMINI-KEY-DO-NOT-LEAK-12345"
    settings = Settings(_env_file=None, gemini_api_key=secret_value)

    assert isinstance(settings.gemini_api_key, SecretStr)
    assert settings.gemini_api_key.get_secret_value() == secret_value
    assert secret_value not in repr(settings)
    assert secret_value not in str(settings)
    assert secret_value not in repr(settings.gemini_api_key)
    assert secret_value not in str(settings.gemini_api_key)
    assert secret_value not in str(settings.model_dump())

    # Trigger a validation error on another field while gemini_api_key is provided;
    # the error output must never expose the secret API key.
    with pytest.raises(ValidationError) as exc_info:
        Settings(
            _env_file=None,
            gemini_api_key=secret_value,
            llm_model="   ",
        )
    assert secret_value not in str(exc_info.value)
    assert secret_value not in repr(exc_info.value)


def test_qa_default_top_k_reranker_interaction() -> None:
    # Disabled reranker allows qa_default_top_k > reranker_candidate_limit (up to retrieval_max_top_k)
    disabled = Settings(
        _env_file=None,
        reranker_enabled=False,
        qa_default_top_k=25,
        reranker_candidate_limit=20,
        retrieval_max_top_k=50,
    )
    assert disabled.qa_default_top_k == 25

    # Enabled reranker allows qa_default_top_k == reranker_candidate_limit
    enabled_exact = Settings(
        _env_file=None,
        reranker_enabled=True,
        qa_default_top_k=20,
        reranker_candidate_limit=20,
        retrieval_max_top_k=50,
    )
    assert enabled_exact.qa_default_top_k == 20
