import pytest


@pytest.fixture(autouse=True)
def simple_token_count(monkeypatch):
    """Count characters instead: tiktoken downloads its data on first use."""
    monkeypatch.setattr("context.manager.count_tokens", lambda text, model: len(text))
