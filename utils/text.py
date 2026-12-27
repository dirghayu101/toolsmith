import tiktoken


def get_encoding(model: str) -> tiktoken.Encoding | None:
    try:
        name = tiktoken.encoding_name_for_model(model)
    except KeyError:
        name = "cl100k_base"  # tiktoken only knows OpenAI's models

    try:
        return tiktoken.get_encoding(name)
    except Exception:
        return None  # it downloads its data on first use, which can fail


def count_tokens(text: str, model: str) -> int:
    encoding = get_encoding(model)
    if encoding is None:
        return estimate_tokens(text)
    return len(encoding.encode(text, disallowed_special=()))


def estimate_tokens(text: str) -> int:
    # on average 1 token is about 4 character
    return max(1, len(text) // 4)
