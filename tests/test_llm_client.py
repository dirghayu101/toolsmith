from types import SimpleNamespace

from openai.types import CompletionUsage
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from client.llm_client import LLMClient, _to_token_usage
from client.response import EventType, StreamEvent, TextDelta, TokenUsage

MESSAGES = [{"role": "user", "content": "Hi"}]
USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def make_chunk(content=None, finish_reason=None, usage=None):
    """Build one streamed chunk, using the SDK's real type."""
    return ChatCompletionChunk.model_validate(
        {
            "id": "test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": content},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": usage,
        }
    )


def make_completion(content):
    """Build one complete, non-streamed response."""
    return ChatCompletion.model_validate(
        {
            "id": "test",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": USAGE,
        }
    )


async def as_stream(chunks):
    """Hand out chunks one at a time, like the network would."""
    for chunk in chunks:
        yield chunk


def make_llm(monkeypatch, response):
    """Return an LLMClient whose API call gives back `response`."""

    async def fake_create(**kwargs):
        return response

    fake_openai = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    llm = LLMClient()
    monkeypatch.setattr(llm, "get_client", lambda: fake_openai)
    return llm


def test_toTokenUsage_detailsMissing_cachedTokensIsZero():
    usage = CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)

    result = _to_token_usage(usage)

    assert result.cached_tokens == 0


async def test_chatCompletion_streaming_yieldsOneTextDeltaPerChunk(monkeypatch):
    chunks = [make_chunk("Hel"), make_chunk("lo"), make_chunk(finish_reason="stop")]
    llm = make_llm(monkeypatch, as_stream(chunks))

    events = [event async for event in llm.chat_completion(MESSAGES, stream=True)]

    texts = [e.text_delta.content for e in events if e.type == EventType.TEXT_DELTA]
    assert texts == ["Hel", "lo"]


async def test_chatCompletion_streamEnds_lastEventHasFinishReasonAndUsage(monkeypatch):
    chunks = [make_chunk("Hello"), make_chunk(finish_reason="stop", usage=USAGE)]
    llm = make_llm(monkeypatch, as_stream(chunks))

    events = [event async for event in llm.chat_completion(MESSAGES, stream=True)]

    assert events[-1] == StreamEvent(
        type=EventType.MESSAGE_COMPLETE,
        finish_reason="stop",
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


async def test_chatCompletion_notStreaming_yieldsOneCompleteEvent(monkeypatch):
    llm = make_llm(monkeypatch, make_completion("Hello"))

    events = [event async for event in llm.chat_completion(MESSAGES, stream=False)]

    assert events == [
        StreamEvent(
            type=EventType.MESSAGE_COMPLETE,
            text_delta=TextDelta("Hello"),
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
    ]
