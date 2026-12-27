from agent.agent import Agent
from agent.events import AgentEvent, AgentEventType
from client.response import StreamEvent, StreamEventType, TextDelta
from tests.fake_llm_client import FakeLLM

ANSWER = [
    StreamEvent(type=StreamEventType.TEXT_DELTA, text_delta=TextDelta("Hel")),
    StreamEvent(type=StreamEventType.TEXT_DELTA, text_delta=TextDelta("lo")),
    StreamEvent(type=StreamEventType.MESSAGE_COMPLETE, finish_reason="stop"),
]
ERROR = StreamEvent(type=StreamEventType.ERROR, error="API error: bad key")


def make_agent(*events):
    """Return an Agent whose model gives back `events`."""
    agent = Agent()
    agent.client = FakeLLM(*events)
    return agent


async def send(agent, message):
    """Send one message and collect every event the agent yields."""
    return [event async for event in agent.run(message)]


async def test_run_modelAnswers_yieldsEventsInOrder():
    agent = make_agent(*ANSWER)

    events = await send(agent, "Hi")

    assert [event.type for event in events] == [
        AgentEventType.AGENT_START,
        AgentEventType.TEXT_DELTA,
        AgentEventType.TEXT_DELTA,
        AgentEventType.TEXT_COMPLETE,
        AgentEventType.AGENT_END,
    ]


async def test_run_modelAnswers_endsWithFullText():
    agent = make_agent(*ANSWER)

    events = await send(agent, "Hi")

    assert events[-1] == AgentEvent.agent_end("Hello")


async def test_run_modelError_yieldsErrorAndEndsWithoutAnswer():
    agent = make_agent(ERROR)

    events = await send(agent, "Hi")

    assert events == [
        AgentEvent.agent_start("Hi"),
        AgentEvent.agent_error("API error: bad key"),
        AgentEvent.agent_end(None),
    ]


async def test_run_secondMessage_sendsWholeConversation():
    agent = make_agent(*ANSWER)

    await send(agent, "Hi")
    await send(agent, "How are you?")

    assert agent.client.received_messages[1:] == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "How are you?"},
    ]


async def test_run_modelError_savesNoAssistantMessage():
    agent = make_agent(ERROR)

    await send(agent, "Hi")

    roles = [message["role"] for message in agent.context_manager.get_messages()]
    assert roles == ["system", "user", "assistant"]


async def test_agent_withBlockEnds_closesClient():
    fake_llm = FakeLLM()

    async with Agent() as agent:
        agent.client = fake_llm

    assert fake_llm.is_closed
