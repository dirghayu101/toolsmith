# Toolsmith

An LLM agent harness written from scratch in Python, without an agent framework.

A harness is the code around a language model: it sends the conversation, handles errors,
runs tools and shows the result. Toolsmith is a project for building each of those parts by
hand.

## Status

Early development. It answers one prompt at a time and does not remember earlier ones.

- [x] Streamed responses, printed as they arrive
- [x] Retries with exponential backoff for temporary API errors
- [x] Typed events between layers
- [x] Command-line interface
- [x] Conversation context
- [ ] Tool calling
- [ ] Type checking and CI
- [ ] Benchmarks and evaluations

## Setup

You need:

- [uv](https://docs.astral.sh/uv/getting-started/installation/), which manages Python and the
  dependencies. It downloads Python 3.12 if you don't have it.
- An [OpenRouter API key](https://openrouter.ai/keys).

1. Clone the repository and install the dependencies:

   ```bash
   git clone https://github.com/dirghayu101/toolsmith.git
   cd toolsmith
   uv sync
   ```

2. Create your `.env` file from the template:

   ```bash
   cp .env.example .env
   ```

3. Open `.env` and set `OPEN_ROUTER_API_KEY` to your key. Keep `OPEN_ROUTER_BASE_URL` as it
   is. `.env` is gitignored, so your key stays out of the repository.

## Usage

```bash
uv run --env-file .env main.py "Explain what an LLM agent is"
```

The command exits with code 1 if the model gives no answer.

The model is set in `LLMClient.chat_completion` in `client/llm_client.py`.

## Architecture

The code has three layers. Each one only uses the layer below it, and answers travel
upwards one event at a time:

```
┌─ main.py ─────────────── shows things to the user ────────────┐
│  _process_message()          returns: str | None              │
└────────────▲──────────────────────────────────────────────────┘
             │ AgentEvent
┌─ agent/agent.py ──────── decides what to do ──────────────────┐
│  run()                       yields: AgentEvent               │
│  _agentic_loop()             yields: AgentEvent               │
└────────────▲──────────────────────────────────────────────────┘
             │ StreamEvent
┌─ client/llm_client.py ── talks to the model ──────────────────┐
│  chat_completion()           yields: StreamEvent              │
│  _stream_response()          yields: StreamEvent              │
└────────────▲──────────────────────────────────────────────────┘
             │ ChatCompletionChunk
        OpenAI SDK
```

The type changes only where one layer meets the next:

- **`StreamEvent`** describes one model call. It keeps the OpenAI SDK's types inside
  `client/`, so another provider can be added without changing the agent.
- **`AgentEvent`** describes the agent's whole run. The agent never prints anything, so the
  same events can feed the command line, a test or another interface.

`chat_completion()` retries rate limits, connection errors and server errors. It stops
retrying once any text has been sent, because a retry would repeat that text.

### Project layout

| Path | Contents |
|---|---|
| `main.py` | Command-line entry point |
| `ui/` | Terminal output |
| `agent/` | The agent and its events |
| `client/` | The model client and its events |
| `tests/` | Unit tests |
| `context/` | The conversation history sent to the model |
| `prompts/` | The system prompt |
| `utils/` | Token counting |

## Tests

```bash
uv run pytest
```

The tests use a fake model client, so they need no API key and make no network calls.
