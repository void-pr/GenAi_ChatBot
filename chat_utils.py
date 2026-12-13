from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

SYSTEM_PROMPT = (
    "You are AskBuddy, a helpful and honest AI assistant. "
    "Answer clearly. If you are unsure, say so rather than inventing facts."
)


def extract_text(content):
    """Convert LangChain message content into displayable text."""

    if content is None:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for part in content:
            if isinstance(part, dict):
                text = part.get("text")

                if text:
                    parts.append(str(text))
            else:
                if part is not None:
                    parts.append(str(part))

        return "\n".join(parts)

    return str(content)

def to_langchain_messages(history, max_messages=10):
    """Convert recent conversation history into LangChain messages."""

    # Keep only the most recent messages
    recent_history = history[-max_messages:] if max_messages > 0 else []

    # Always include the system prompt
    messages = [SystemMessage(content=SYSTEM_PROMPT)]

    for item in recent_history:
        if item["role"] == "user":
            messages.append(HumanMessage(content=item["content"]))

        elif item["role"] == "assistant":
            messages.append(AIMessage(content=item["content"]))

    return messages

def stream_response(llm, messages):
    """Yield text chunks from a LangChain chat model."""
    for chunk in llm.stream(messages):
        text = extract_text(chunk.content)
        if text:
            yield text
