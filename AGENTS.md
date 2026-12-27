# Toolsmith

An LLM agent harness written from scratch in Python. It is a portfolio project, so code
quality and how easy that quality is to see matter as much as the features.

`CLAUDE.md` is a symlink to this file. Edit `AGENTS.md` only; both stay in sync.

## Who does what

The developer writes the **core harness** by hand. That is the point of the project.
The agent makes it production ready around that core.

| Owner | Scope |
|---|---|
| Developer | Core harness logic: the client wrapper, the agent/turn loop, tool calling, message handling, and any other runtime code under `client/` and future core packages. |
| Agent | Tests, CI/CD, benchmarks, evaluations (ways to assess the harness), type-checking and lint config, dev tooling, README and setup docs. |

Rules that follow from this:

1. **Do not write or rewrite core harness code** unless the developer asks for it
   explicitly. That includes "small fixes".
2. When a test, type check or benchmark exposes a bug in core code, **report it** (file,
   line, failing input, what was expected) and let the developer fix it. Suggest a fix
   in prose if it helps; do not apply it.
3. Test code may reshape *how it calls* core code (fixtures, fakes), but never change
   core behaviour to make a test pass.
4. If a test is hard to write because the core code is hard to test (for example the
   OpenAI client is created at import time and cannot be swapped out), say so and
   explain the design change that would help. The developer decides.
5. The developer knows TypeScript and is new to Python. Explain in full, not in one-line
   summaries. For a bug, show the current line, an input that triggers it, what happens,
   what should happen, and why the fix works. For tests, CI, benchmarks and evals, also
   explain why this approach, what it catches, and what it misses.

## Stack and tooling

- Python 3.12. Dependencies are managed with **uv**: `pyproject.toml` plus `uv.lock`,
  both committed. `.venv` is gitignored.
- Add packages with `uv add <pkg>`, dev-only tools with `uv add --dev <pkg>`. Never
  `pip install` into the venv: the package would not be recorded.
- Run things with `uv run <cmd>`. A fresh clone sets up with `uv sync`.
- Runtime dependencies: `openai` (`>=3.74,<4`), `click` (command line), `rich` (terminal
  output) and `tiktoken` (token counts).
- Type checking: mypy in strict mode (`[tool.mypy] strict = true`). Tests: pytest.

Current state (2026-12-27): `client/llm_client.py` streams typed events
(`client/response.py`) from OpenRouter and retries temporary errors with exponential
backoff. `agent/agent.py` wraps one model call and yields `AgentEvent`s
(`agent/events.py`). `context/manager.py` keeps the conversation and adds the system prompt
(`prompts/system.py`). `utils/text.py` counts tokens with an OpenAI tokenizer, so counts for
other models are estimates. There are no tools yet, although the system prompt already
describes some. `main.py` is a Click CLI that takes one prompt and prints the answer through
`ui/tui.py` (Rich). Tests mirror the source folders (`tests/agent/`, `tests/client/`, ...),
with shared stand-ins in `tests/fake_llm_client.py`. mypy and CI are **not added yet**. Update this
section as that changes.

## Testing

- TDD: write a failing test, confirm it fails for the right reason, then make it pass.
- One test per exit point (return value, state change, or outgoing call). Name tests
  `unit_scenario_expectation`, e.g. `ask_contentIsNone_raisesValueError`.
- **Unit tests never call the real OpenAI API.** Use a fake client: a **stub** for API
  responses (incoming data), a **mock** only when the outgoing call itself is the
  result being checked. At most one mock per test.
- Test the harness's own logic: message building, tool-call parsing and dispatch, the
  turn loop and its stop conditions, retries, error handling. Do not test the model's
  answers in unit tests.
- Prefer a few tests aimed at real behaviour over chasing a coverage percentage.

## Benchmarks and evaluations

Kept apart from unit tests, because they are slow, can cost money and give answers that
change from run to run.

- **Benchmarks** measure the harness itself: latency it adds, tokens per task, turns per
  task, memory. Where possible run them against a fake client too, so the numbers show
  harness overhead and not network noise.
- **Evals** check whether the harness gets tasks done with a real model: task suites
  with checkable outcomes, tool-use correctness, recovery from tool errors, behaviour on
  hostile or malformed tool output. Score with deterministic checks first; use an
  LLM-as-judge only where no deterministic check exists, and record which one scored
  each case.
- Real-API runs are **opt-in** (a separate command or pytest marker, needing an API key)
  and never run on every push in CI.
- Record results with the commit SHA and model name, so runs can be compared over time.

## CI/CD

- On every push and PR: `uv sync`, `uv run mypy .`, `uv run pytest`, with no API key
  needed.
- Real-API evals run only on manual dispatch or a schedule, with the key held in CI
  secrets.
- Show a CI status badge at the top of the README.

## Secrets

- The OpenRouter key comes from the `OPEN_ROUTER_API_KEY` environment variable. Never hardcode it
  and never commit it. Do not read `.env` files.
- Secrets live only in `.env` (or `.env.local`), both gitignored. `.env.example` is the
  committed template that lists the variable names with empty values; keep it in sync.
- The code loads `.env` at run time (for example `uv run --env-file .env main.py`). Do not
  `source .env` in the shell that starts an agent: the agent would inherit the values.
- `.claude/settings.json` enforces this for Claude Code: deny rules on `.env` for the
  file tools, and the OS-level sandbox (`denyRead` on `.env`, `OPENAI_API_KEY` and
  `OPEN_ROUTER_API_KEY` removed from the environment, no running commands outside the sandbox). Deny rules alone are not
  enough: a 2026-12-20 test showed they block `cat` but not a command that builds the file
  name at run time. Real-API evals therefore run in the developer's own terminal.

## Git

- Commit or push only when the developer asks.
