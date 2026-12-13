from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from chat_utils import (
    SYSTEM_PROMPT,
    extract_text,
    stream_response,
    to_langchain_messages,
)

def test_extract_text_returns_string_unchanged():
    assert extract_text("hello") == "hello"


def test_extract_text_joins_text_blocks():
    assert extract_text([{"text": "hello"}, {"text": "world"}]) == "hello\nworld"


def test_extract_text_ignores_non_text_blocks():
    assert extract_text([{"type": "image"}, "fallback"]) == "fallback"


def test_history_conversion_preserves_roles_and_order():
    messages = to_langchain_messages([
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "How are you?"},
    ])
    assert isinstance(messages[0], SystemMessage)
    assert messages[0].content == SYSTEM_PROMPT
    assert isinstance(messages[1], HumanMessage)
    assert isinstance(messages[2], AIMessage)
    assert isinstance(messages[3], HumanMessage)
    assert [message.content for message in messages[1:]] == [
        "Hi", "Hello", "How are you?"
    ]

def test_history_conversion_limits_recent_messages():
    history = []

    for i in range(12):
        role = "user" if i % 2 == 0 else "assistant"
        history.append({
            "role": role,
            "content": f"Message {i + 1}"
        })

    messages = to_langchain_messages(history, max_messages=10)

    # System prompt + latest 10 messages
    assert len(messages) == 11

    # First message must always be the system prompt
    assert isinstance(messages[0], SystemMessage)

    # Oldest two messages should be excluded
    assert messages[1].content == "Message 3"

    # Latest message should be retained
    assert messages[-1].content == "Message 12"


def test_history_conversion_keeps_system_prompt_for_empty_history():
    messages = to_langchain_messages([], max_messages=10)

    assert len(messages) == 1
    assert isinstance(messages[0], SystemMessage)


def test_history_conversion_with_zero_limit():
    history = [
        {"role": "user", "content": "Hello"}
    ]

    messages = to_langchain_messages(history, max_messages=0)

    assert len(messages) == 1
    assert isinstance(messages[0], SystemMessage)


class FakeChunk:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    def __init__(self, chunks):
        self.chunks = chunks
        self.received_messages = None

    def stream(self, messages):
        self.received_messages = messages
        yield from self.chunks


def test_stream_response_yields_chunks_in_order():
    llm = FakeLLM([
        FakeChunk("Hello "),
        FakeChunk("there"),
        FakeChunk("!"),
    ])

    result = list(stream_response(llm, ["test message"]))

    assert result == ["Hello ", "there", "!"]
    assert llm.received_messages == ["test message"]


def test_stream_response_ignores_empty_chunks():
    llm = FakeLLM([
        FakeChunk("Hello"),
        FakeChunk(""),
        FakeChunk(None),
        FakeChunk(" world"),
    ])

    result = list(stream_response(llm, []))

    assert result == ["Hello", " world"]


def test_stream_response_handles_structured_content():
    llm = FakeLLM([
        FakeChunk([{"text": "Hello"}, {"text": " world"}]),
    ])

    result = list(stream_response(llm, []))

    assert result == ["Hello\n world"]
