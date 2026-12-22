"""Streamlit onboarding for hosted and local LLM providers."""

import streamlit as st

from llm_provider import (
    LlmConfig,
    default_model_for,
    get_secret,
    key_name_for,
    validate_llm_config,
)


def require_llm_config(provider: str) -> LlmConfig:
    """Return a verified configuration or stop on the connection screen."""
    if "llm_configs" not in st.session_state:
        st.session_state.llm_configs = {}

    saved = st.session_state.llm_configs.get(provider)
    if saved:
        st.sidebar.success(f"{provider} · {saved.model}")
        if st.sidebar.button("Change model or connection", use_container_width=True):
            del st.session_state.llm_configs[provider]
            st.rerun()
        return saved

    with st.form(f"connect-{provider}"):
        st.subheader(f"Connect {provider}")
        model = st.text_input(
            "Model name",
            value=default_model_for(provider),
            help="Enter a model ID available from this provider.",
        ).strip()

        key_name = key_name_for(provider)
        configured_key = get_secret(key_name) if key_name else None
        entered_key = None
        if key_name and not configured_key:
            entered_key = st.text_input(
                f"{provider} API key",
                type="password",
                placeholder="Paste your API key",
            )
        elif provider == "Ollama":
            st.caption(
                "Ollama works with a locally running AskBuddy. A hosted server cannot "
                "reach Ollama on your laptop. The local URL is http://127.0.0.1:11434."
            )
        else:
            st.caption(f"Using {key_name} from the application configuration.")

        connect = st.form_submit_button(
            f"Verify and connect {provider}", use_container_width=True
        )

    requested = LlmConfig(
        provider=provider,
        model=model,
        api_key=configured_key or (entered_key.strip() if entered_key else None),
    )

    if connect:
        try:
            with st.spinner(f"Connecting to {provider}..."):
                validate_llm_config(requested)
            st.session_state.llm_configs[provider] = requested
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

    st.stop()
