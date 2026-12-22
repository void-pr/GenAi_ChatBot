from dotenv import load_dotenv
import streamlit as st

from chat_utils import extract_text, stream_response, to_langchain_messages
from llm_provider import build_llm
from provider_setup import require_llm_config
from rag import (
    MAX_FILE_MB,
    MAX_FILES,
    NO_EVIDENCE,
    DocumentIndex,
    grounded_messages,
    read_document,
    validate_answer,
)

load_dotenv()

st.set_page_config(page_title="AskBuddy", page_icon="🤖")
st.title("AskBuddy 🤖")
st.caption("Chat with Groq or Gemini, or ask questions about your documents.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Settings")
    provider = st.selectbox(
        "LLM provider", options=["Groq", "Gemini", "OpenAI", "Ollama"]
    )
    mode = st.radio("Chat mode", ["General chat", "Ask documents"])
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if mode == "Ask documents":
        st.header("Documents")
        st.caption(
            f"Up to {MAX_FILES} files, {MAX_FILE_MB} MB each. The index stays in "
            "this session. Your question and selected excerpts go to your chosen AI provider."
        )
        with st.form("documents", clear_on_submit=True):
            files = st.file_uploader(
                "Upload searchable PDF, Markdown, or UTF-8 text",
                type=["pdf", "md", "txt"],
                accept_multiple_files=True,
            )
            build_index = st.form_submit_button("Index documents")

        if build_index:
            try:
                if not 1 <= len(files) <= MAX_FILES:
                    raise ValueError(f"Select between 1 and {MAX_FILES} files.")
                passages = []
                for file in files:
                    try:
                        passages.extend(read_document(file.name, file.getvalue()))
                    except ValueError as exc:
                        raise ValueError(f"{file.name}: {exc}") from exc
                st.session_state.document_index = DocumentIndex(passages)
                st.session_state.document_names = [file.name for file in files]
                st.session_state.messages = [
                    message for message in st.session_state.messages
                    if message.get("mode") != "Ask documents"
                ]
            except ValueError as exc:
                st.error(str(exc))

        for name in st.session_state.get("document_names", []):
            st.text(name)
        if "document_index" in st.session_state and st.button("Remove documents"):
            del st.session_state.document_index
            del st.session_state.document_names
            st.session_state.messages = [
                message for message in st.session_state.messages
                if message.get("mode") != "Ask documents"
            ]
            st.rerun()

llm_config = require_llm_config(provider)


def render_document_answer(answer, sources):
    st.text(answer)
    if sources:
        with st.expander("View cited excerpts"):
            for number, passage in sources:
                st.text(f"[S{number}] {passage.location}")
                st.text(passage.text)


history = [
    message for message in st.session_state.messages
    if message.get("mode", "General chat") == mode
]
for message in history:
    with st.chat_message(message["role"]):
        if mode == "Ask documents":
            render_document_answer(message["content"], message.get("sources", []))
        else:
            st.markdown(message["content"])

index = st.session_state.get("document_index")
needs_documents = mode == "Ask documents" and index is None
if needs_documents:
    st.info("Index documents from the sidebar to ask your first question.")
query = st.chat_input("Ask AskBuddy a question", disabled=needs_documents, max_chars=4_000)

if query and query.strip():
    user_message = {"role": "user", "content": query, "mode": mode}
    with st.chat_message("user"):
        if mode == "Ask documents":
            st.text(query)
        else:
            st.markdown(query)

    with st.chat_message("assistant"):
        try:
            sources = []
            if mode == "Ask documents":
                matches = index.search(query)
                answer = NO_EVIDENCE
                if matches:
                    llm = build_llm(llm_config)
                    response = llm.invoke(grounded_messages(query, matches))
                    answer, sources = validate_answer(extract_text(response.content), matches)
                render_document_answer(answer, sources)
            else:
                llm = build_llm(llm_config)
                messages = to_langchain_messages([*history, user_message])
                answer = st.write_stream(stream_response(llm, messages))
                if not answer:
                    raise ValueError("The provider returned an empty response. Try again.")

            st.session_state.messages.extend([
                user_message,
                {"role": "assistant", "content": answer, "mode": mode, "sources": sources},
            ])
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"{provider} request failed. Check the API key, model name, and provider availability.")
            st.caption(f"Error type: {type(exc).__name__}")
