"""Provider-neutral model configuration for AskBuddy."""

import os
from dataclasses import dataclass

import streamlit as st
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI


PROVIDER_DEFAULTS = {
    "Groq": "openai/gpt-oss-120b",
    "Gemini": "gemini-3.5-flash-lite",
    "OpenAI": "gpt-4o-mini",
    "Ollama": "llama3.2",
}


@dataclass(frozen=True)
class LlmConfig:
    provider: str
    model: str
    api_key: str | None = None


def get_secret(name: str) -> str | None:
    """Read a secret from Streamlit Cloud or the local environment."""
    try:
        value = st.secrets.get(name)
        if value:
            value = str(value)
            if not (value.startswith("your_") and value.endswith("_here")):
                return value
    except Exception:
        pass
    value = os.getenv(name)
    if value and value.startswith("your_") and value.endswith("_here"):
        return None
    return value


def key_name_for(provider: str) -> str | None:
    names = {
        "Groq": "GROQ_API_KEY",
        "Gemini": "GOOGLE_API_KEY",
        "OpenAI": "OPENAI_API_KEY",
        "Ollama": None,
    }
    if provider not in names:
        raise ValueError(f"Unsupported LLM provider: {provider}")
    return names[provider]


def default_model_for(provider: str) -> str:
    if provider not in PROVIDER_DEFAULTS:
        raise ValueError(f"Unsupported LLM provider: {provider}")
    environment_name = {
        "Groq": "GROQ_MODEL",
        "Gemini": "GEMINI_MODEL",
        "OpenAI": "OPENAI_MODEL",
        "Ollama": "OLLAMA_MODEL",
    }[provider]
    return os.getenv(environment_name, PROVIDER_DEFAULTS[provider])


def build_llm(config: LlmConfig):
    """Build the selected model behind a provider-neutral interface."""
    if not config.model.strip():
        raise ValueError("Enter a model name before connecting.")

    if config.provider == "Groq":
        if not config.api_key:
            raise ValueError("GROQ_API_KEY is missing. Connect Groq in the app.")
        return ChatGroq(model=config.model, api_key=config.api_key, temperature=0.2)

    if config.provider == "Gemini":
        if not config.api_key:
            raise ValueError("GOOGLE_API_KEY is missing. Connect Gemini in the app.")
        return ChatGoogleGenerativeAI(
            model=config.model,
            google_api_key=config.api_key,
            temperature=0.2,
        )

    if config.provider == "OpenAI":
        if not config.api_key:
            raise ValueError("OPENAI_API_KEY is missing. Connect OpenAI in the app.")
        return ChatOpenAI(model=config.model, api_key=config.api_key, temperature=0.2)

    if config.provider == "Ollama":
        return ChatOllama(
            model=config.model,
            base_url="http://127.0.0.1:11434",
            temperature=0.2,
        )

    raise ValueError(f"Unsupported LLM provider: {config.provider}")


def validate_llm_config(config: LlmConfig) -> None:
    """Verify credentials, model access, and the provider connection."""
    try:
        llm = build_llm(config)
        llm.invoke([HumanMessage(content="Reply with only: OK")])
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            f"{config.provider} could not connect to model '{config.model}'. Check "
            "the credentials, model name, provider availability, and internet connection."
        ) from exc
