import pytest
from click.testing import CliRunner

from client.response import StreamEvent, StreamEventType, TextDelta
from main import main
from tests.fake_llm_client import FakeLLM

ANSWER = StreamEvent(type=StreamEventType.TEXT_DELTA, text_delta=TextDelta("Hello"))
ERROR = StreamEvent(type=StreamEventType.ERROR, error="API error: bad key")
ERROR_WITH_BRACKETS = StreamEvent(
    type=StreamEventType.ERROR, error="API error: unknown field [/messages]"
)


@pytest.fixture
def run_cli(monkeypatch):
    """Return a function that runs the CLI with a model that gives back `event`."""

    def run(event):
        monkeypatch.setattr("agent.agent.LLMClient", lambda: FakeLLM(event))
        return CliRunner().invoke(main, ["Hi"])

    return run


def test_main_modelAnswers_printsAnswer(run_cli):
    assert "Hello" in run_cli(ANSWER).output


def test_main_modelAnswers_exitsWithZero(run_cli):
    assert run_cli(ANSWER).exit_code == 0


def test_main_modelError_printsReasonUnchanged(run_cli):
    output = run_cli(ERROR_WITH_BRACKETS).output
    assert "API error: unknown field [/messages]" in output


def test_main_modelError_exitsWithOne(run_cli):
    result = run_cli(ERROR)

    # A crash also gives exit code 1, so check that this was a deliberate exit.
    assert isinstance(result.exception, SystemExit)
    assert result.exit_code == 1
