import asyncio
import os
from typing import Any, AsyncGenerator
from openai import (
    APIConnectionError,
    APIError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from openai.types import CompletionUsage

from client.response import StreamEventType, StreamEvent, TextDelta, TokenUsage

# Temporary failures: the same request may work a moment later.
RETRYABLE_ERRORS = (RateLimitError, APIConnectionError, InternalServerError)


def _backoff_seconds(attempt: int) -> int:
    """Exponential backoff: 1, 2, 4, ... seconds for attempts 0, 1, 2, ..."""
    return 2**attempt


def _to_error_event(error: APIError) -> StreamEvent:
    if isinstance(error, RateLimitError):
        label = "Rate limit exceeded"
    elif isinstance(error, APIConnectionError):
        label = "Connection error"
    else:
        label = "API error"
    return StreamEvent(type=StreamEventType.ERROR, error=f"{label}: {error}")


def _to_token_usage(usage: CompletionUsage) -> TokenUsage:
    details = usage.prompt_tokens_details
    cached = details.cached_tokens if details else None
    return TokenUsage(
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        cached_tokens=cached or 0,
    )


class LLMClient:
    def __init__(self) -> None:
        self._client: AsyncOpenAI | None = None
        self._max_retries: int = 3

    def get_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=os.environ.get("OPEN_ROUTER_API_KEY"),
                base_url=os.environ.get("OPEN_ROUTER_BASE_URL"),
                max_retries=0,  # chat_completion does the retrying
            )
        return self._client

    async def close(self) -> None:
        if self._client:
            await self._client.close()
            self._client = None

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        stream: bool = True,
    ) -> AsyncGenerator[StreamEvent, None]:
        client = self.get_client()
        kwargs = {
            "model": "nvidia/nemotron-3.5-super-vl:free",
            "messages": messages,
            "stream": stream,
        }
        send_request = self._stream_response if stream else self._non_stream_response

        for attempt in range(self._max_retries + 1):
            has_yielded = False
            try:
                async for event in send_request(client, kwargs):
                    has_yielded = True
                    yield event
                return
            except APIError as e:
                # Retrying after some text was sent would send that text again.
                can_retry = isinstance(e, RETRYABLE_ERRORS) and not has_yielded
                if not can_retry or attempt == self._max_retries:
                    yield _to_error_event(e)
                    return
            await asyncio.sleep(_backoff_seconds(attempt))

    async def _stream_response(
        self,
        client: AsyncOpenAI,
        kwargs: dict[str, Any],
    ) -> AsyncGenerator[StreamEvent, None]:
        response = await client.chat.completions.create(**kwargs)

        finish_reason: str | None = None
        usage: TokenUsage | None = None
        async for chunk in response:
            if chunk.usage:
                usage = _to_token_usage(chunk.usage)
            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            delta = choice.delta

            if choice.finish_reason:
                finish_reason = choice.finish_reason

            if delta.content:
                yield StreamEvent(
                    type=StreamEventType.TEXT_DELTA,
                    text_delta=TextDelta(delta.content),
                )
        yield StreamEvent(
            type=StreamEventType.MESSAGE_COMPLETE,
            finish_reason=finish_reason,
            usage=usage,
        )

    async def _non_stream_response(
        self,
        client: AsyncOpenAI,
        kwargs: dict[str, Any],
    ) -> AsyncGenerator[StreamEvent, None]:
        response = await client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        message = choice.message

        text_delta = None
        if message.content:
            text_delta = TextDelta(content=message.content)

        usage = None
        if response.usage:
            usage = _to_token_usage(response.usage)

        yield StreamEvent(
            type=StreamEventType.MESSAGE_COMPLETE,
            text_delta=text_delta,
            finish_reason=choice.finish_reason,
            usage=usage,
        )
