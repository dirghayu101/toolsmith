import tiktoken

from utils.text import count_tokens


def test_countTokens_tokenizerUnavailable_usesEstimate(monkeypatch):
    def fail(name):
        raise ConnectionError("offline")

    monkeypatch.setattr("utils.text.tiktoken.get_encoding", fail)

    assert count_tokens("12345678", "unknown-model") == 2


def test_countTokens_textLooksLikeSpecialToken_isCounted(monkeypatch):
    # A tiny tokenizer where every byte is one token, so nothing is downloaded.
    tiny = tiktoken.Encoding(
        "tiny",
        pat_str=r"(?s).",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={"<|endoftext|>": 256},
    )
    monkeypatch.setattr("utils.text.tiktoken.get_encoding", lambda name: tiny)

    assert count_tokens("<|endoftext|>", "unknown-model") == 13
