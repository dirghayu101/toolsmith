from types import SimpleNamespace

import httpx2
import pytest
from openai import (
    APIConnectionError,
    AuthenticationError,
    InternalServerError,
    RateLimitError,
)
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from client.llm_client import LLMClient, _to_token_usage
from client.response import StreamEventType, StreamEvent, TextDelta, TokenUsage

MESSAGES = [{"role": "user", "content": "Hi"}]
USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
REQUEST = httpx2.Request("POST", "https://test.invalid")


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


def status_error(error_class, status_code):
    """Build the error the SDK raises for an HTTP error status."""
    response = httpx2.Response(status_code, request=REQUEST)
    return error_class("test error", response=response, body=None)


def connection_error():
    return APIConnectionError(request=REQUEST)


async def as_stream(chunks, error=None):
    """Hand out chunks one at a time, then fail with `error` if one is given."""
    for chunk in chunks:
        yield chunk
    if error:
        raise error


def make_llm(monkeypatch, *outcomes):
    """Return an LLMClient whose API calls give back `outcomes`, one per call.

    An outcome that is an exception is raised instead of returned.
    """
    remaining = list(outcomes)

    async def fake_create(**kwargs):
        outcome = remaining.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    fake_openai = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    llm = LLMClient()
    monkeypatch.setattr(llm, "get_client", lambda: fake_openai)
    return llm


@pytest.fixture
def sleeps(monkeypatch):
    """Skip real waiting, and record how long each wait would have been."""
    recorded = []

    async def fake_sleep(seconds):
        recorded.append(seconds)

    monkeypatch.setattr("client.llm_client.asyncio.sleep", fake_sleep)
    return recorded


def test_toTokenUsage_detailsMissing_cachedTokensIsZero():
    usage = CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)

    result = _to_token_usage(usage)

    assert result.cached_tokens == 0


async def test_chatCompletion_streaming_yieldsOneTextDeltaPerChunk(monkeypatch):
    chunks = [make_chunk("Hel"), make_chunk("lo"), make_chunk(finish_reason="stop")]
    llm = make_llm(monkeypatch, as_stream(chunks))

    events = [event async for event in llm.chat_completion(MESSAGES, stream=True)]

    texts = [
        e.text_delta.content for e in events if e.type == StreamEventType.TEXT_DELTA
    ]
    assert texts == ["Hel", "lo"]


async def test_chatCompletion_streamEnds_lastEventHasFinishReasonAndUsage(monkeypatch):
    chunks = [make_chunk("Hello"), make_chunk(finish_reason="stop", usage=USAGE)]
    llm = make_llm(monkeypatch, as_stream(chunks))

    events = [event async for event in llm.chat_completion(MESSAGES, stream=True)]

    assert events[-1] == StreamEvent(
        type=StreamEventType.MESSAGE_COMPLETE,
        finish_reason="stop",
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


async def test_chatCompletion_notStreaming_yieldsOneCompleteEvent(monkeypatch):
    llm = make_llm(monkeypatch, make_completion("Hello"))

    events = [event async for event in llm.chat_completion(MESSAGES, stream=False)]

    assert events == [
        StreamEvent(
            type=StreamEventType.MESSAGE_COMPLETE,
            text_delta=TextDelta("Hello"),
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
    ]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(status_error(RateLimitError, 429), id="rate_limit"),
        pytest.param(connection_error(), id="connection"),
        pytest.param(status_error(InternalServerError, 503), id="server"),
    ],
)
async def test_chatCompletion_temporaryErrorThenSuccess_yieldsOnlyTheAnswer(
    monkeypatch, sleeps, error
):
    llm = make_llm(monkeypatch, error, make_completion("Hello"))

    events = [event async for event in llm.chat_completion(MESSAGES, stream=False)]

    assert [e.type for e in events] == [StreamEventType.MESSAGE_COMPLETE]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(status_error(RateLimitError, 429), id="rate_limit"),
        pytest.param(connection_error(), id="connection"),
    ],
)
async def test_chatCompletion_everyAttemptFails_waitDoublesEachTime(
    monkeypatch, sleeps, error
):
    llm = make_llm(monkeypatch, *[error] * 4)

    [event async for event in llm.chat_completion(MESSAGES, stream=False)]

    assert sleeps == [1, 2, 4]


async def test_chatCompletion_everyAttemptFails_yieldsOneErrorEvent(
    monkeypatch, sleeps
):
    llm = make_llm(monkeypatch, *[status_error(RateLimitError, 429)] * 4)

    events = [event async for event in llm.chat_completion(MESSAGES, stream=False)]

    assert events == [
        StreamEvent(type=StreamEventType.ERROR, error="Rate limit exceeded: test error")
    ]


async def test_chatCompletion_permanentError_yieldsErrorWithoutRetrying(
    monkeypatch, sleeps
):
    bad_key = status_error(AuthenticationError, 401)
    llm = make_llm(monkeypatch, bad_key, make_completion("never reached"))

    events = [event async for event in llm.chat_completion(MESSAGES, stream=False)]

    assert events == [
        StreamEvent(type=StreamEventType.ERROR, error="API error: test error")
    ]


async def test_chatCompletion_streamDropsAfterText_doesNotRepeatText(
    monkeypatch, sleeps
):
    dropped = as_stream([make_chunk("Hel")], error=connection_error())
    retried = as_stream([make_chunk("Hel"), make_chunk("lo")])
    llm = make_llm(monkeypatch, dropped, retried)

    events = [event async for event in llm.chat_completion(MESSAGES, stream=True)]

    assert [e.type for e in events] == [
        StreamEventType.TEXT_DELTA,
        StreamEventType.ERROR,
    ]


def test_getClient_newClient_turnsOffSdkRetries(monkeypatch):
    monkeypatch.setenv("OPEN_ROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPEN_ROUTER_BASE_URL", "https://test.invalid")

    client = LLMClient().get_client()

    assert client.max_retries == 0
