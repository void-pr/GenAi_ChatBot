import pytest

import llm_provider
from llm_provider import LlmConfig


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        ("Groq", "GROQ_API_KEY"),
        ("Gemini", "GOOGLE_API_KEY"),
        ("OpenAI", "OPENAI_API_KEY"),
        ("Ollama", None),
    ],
)
def test_key_name_for_supported_providers(provider, expected):
    assert llm_provider.key_name_for(provider) == expected


def test_build_groq_uses_selected_model(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        llm_provider, "ChatGroq", lambda **kwargs: captured.update(kwargs) or "client"
    )
    result = llm_provider.build_llm(LlmConfig("Groq", "custom-groq", "key"))
    assert result == "client"
    assert captured == {"model": "custom-groq", "api_key": "key", "temperature": 0.2}


def test_build_gemini_uses_selected_model(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        llm_provider,
        "ChatGoogleGenerativeAI",
        lambda **kwargs: captured.update(kwargs) or "client",
    )
    result = llm_provider.build_llm(LlmConfig("Gemini", "custom-gemini", "key"))
    assert result == "client"
    assert captured == {
        "model": "custom-gemini",
        "google_api_key": "key",
        "temperature": 0.2,
    }


def test_build_openai_uses_selected_model(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        llm_provider, "ChatOpenAI", lambda **kwargs: captured.update(kwargs) or "client"
    )
    result = llm_provider.build_llm(LlmConfig("OpenAI", "custom-openai", "key"))
    assert result == "client"
    assert captured == {"model": "custom-openai", "api_key": "key", "temperature": 0.2}


def test_build_ollama_uses_model_and_server(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        llm_provider, "ChatOllama", lambda **kwargs: captured.update(kwargs) or "client"
    )
    result = llm_provider.build_llm(LlmConfig("Ollama", "qwen3"))
    assert result == "client"
    assert captured == {
        "model": "qwen3",
        "base_url": "http://127.0.0.1:11434",
        "temperature": 0.2,
    }


@pytest.mark.parametrize(
    ("provider", "expected_key"),
    [
        ("Groq", "GROQ_API_KEY"),
        ("Gemini", "GOOGLE_API_KEY"),
        ("OpenAI", "OPENAI_API_KEY"),
    ],
)
def test_hosted_provider_requires_key(provider, expected_key):
    with pytest.raises(ValueError, match=expected_key):
        llm_provider.build_llm(LlmConfig(provider, "model"))


def test_blank_model_is_rejected():
    with pytest.raises(ValueError, match="model name"):
        llm_provider.build_llm(LlmConfig("Ollama", "  "))


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        llm_provider.build_llm(LlmConfig("Unknown", "model"))


def test_validation_makes_provider_request(monkeypatch):
    captured = {}

    class FakeLlm:
        def invoke(self, messages):
            captured["message"] = messages[0].content

    config = LlmConfig("OpenAI", "gpt-test", "key")
    monkeypatch.setattr(
        llm_provider,
        "build_llm",
        lambda received: captured.update(config=received) or FakeLlm(),
    )
    llm_provider.validate_llm_config(config)
    assert captured == {"config": config, "message": "Reply with only: OK"}


def test_validation_hides_provider_error(monkeypatch):
    class BrokenLlm:
        def invoke(self, messages):
            raise RuntimeError("provider response may contain sensitive details")

    monkeypatch.setattr(llm_provider, "build_llm", lambda config: BrokenLlm())
    config = LlmConfig("Gemini", "gemini-test", "bad-key")
    with pytest.raises(ValueError, match="could not connect") as exc:
        llm_provider.validate_llm_config(config)
    assert "sensitive details" not in str(exc.value)


def test_default_model_can_be_overridden(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "gpt-custom")
    assert llm_provider.default_model_for("OpenAI") == "gpt-custom"


def test_example_placeholder_is_not_treated_as_real_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "your_openai_api_key_here")
    assert llm_provider.get_secret("OPENAI_API_KEY") is None
