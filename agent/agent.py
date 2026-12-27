from __future__ import annotations
from context.manager import ContextManager
from typing import AsyncGenerator
from agent.events import AgentEvent, AgentEventType
from client.llm_client import LLMClient
from client.response import StreamEventType


class Agent:
    def __init__(self):
        self.client = LLMClient()
        self.context_manager = ContextManager()

    async def run(
        self,
        message: str,
    ) -> AsyncGenerator[AgentEvent, None]:
        yield AgentEvent.agent_start(message)
        self.context_manager.add_user_message(message)
        final_response: str | None = None

        async for agent_event in self._agentic_loop(message):
            yield agent_event

            if agent_event.type == AgentEventType.TEXT_COMPLETE:
                final_response = agent_event.data.get("content")

        yield AgentEvent.agent_end(final_response)

    async def _agentic_loop(
        self,
        message: str,
    ) -> AsyncGenerator[AgentEvent, None]:
        response_text = ""
        async for stream_event in self.client.chat_completion(
            self.context_manager.get_messages(),
            True,
        ):
            if stream_event.type == StreamEventType.TEXT_DELTA:
                if stream_event.text_delta:
                    content = stream_event.text_delta.content
                    response_text += content
                    yield AgentEvent.text_delta(content)
            elif stream_event.type == StreamEventType.ERROR:
                yield AgentEvent.agent_error(
                    stream_event.error or "Unknown error occurred.",
                )
        self.context_manager.add_assistant_message(
            response_text or "",
        )
        if response_text:
            yield AgentEvent.text_complete(response_text)

    async def __aenter__(self) -> Agent:
        return self

    async def __aexit__(
        self,
        exc_type,
        exc,
        tb,
    ) -> None:
        if self.client:
            await self.client.close()
            self.client = None
