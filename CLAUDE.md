# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# WeatherAgent

A public portfolio project for learning to test an LLM agent: PydanticAI with Open-Meteo data. Phases 0, 1, 3a (service) and 3b (chat page) are done. Phase 2 is half done: the agent runs on swappable local open-weight models through Ollama (`qwen3:4b`, `granite4.2:8b`, `gemma4:26b`), with Claude Haiku 5.5 as a baseline, and `evals/` holds the frozen world, golden cases and code graders. Still to do in phase 2: the model matrix runs (step 3; the runner `evals/run.py` exists), an LLM judge and Langfuse tracing; which model goes to production is decided at the end of phase 2. Ukrainian (any Cyrillic) and Polish questions, including a place name with a Polish letter such as "Puławy", are answered in English and translated by DeepL in the service; `evals/` runs as if the translator were on and grades the agent's own reply language. Check `research/plan.md` before building a phase; its locked decisions and "Changes during the build" section apply, and the latter overrides earlier decisions.

## Layout

- `research/`: notes, API comparisons and design research for the agent. Put research write-ups here as Markdown, not in the project root. `research/plan.md` holds the locked v1 decisions and build phases.
- `src/weather_core/`: weather clients and models, no LLM code. `src/weather_agent/`: the PydanticAI agent (`agent.py`: tools, instructions, the `{kind, text}` reply and `ask()`, which takes earlier turns as plain text; `model.py` is the only place models and their settings are defined, as named profiles selected by `WEATHER_MODEL`, e.g. `ollama:qwen3:4b`; the default is `ollama:granite4.2:8b`). `src/weather_api/`: the FastAPI service (`app.py`: `/chat`, `/chat/stream`, rate limit, one model slot, run timeout; `translation.py`: DeepL).
- `tests/{unit,security,...}/`: one folder per test layer; mark each test with its layer.
- `src/weather_api/static/`: the chat page (phase 3b), plain HTML, CSS and ES modules with no build step. `app.js` runs it, `sse.js` parses the event stream, `fake-stream.js` replays recorded events (the page uses `/chat/stream` by default; `?source=fake` replays them, as the UI tests do). The avatar is an SVG whose look follows `data-avatar-state` (`idle`, `thinking`, or the reply `kind`). Answers are written with `textContent` only; a test fails if that changes.
- `evals/`: evaluation of the agent with Pydantic Evals. `world.py` is the frozen world (fixed clock, fixed places, deterministic forecasts), `golden.py` the golden cases, `graders.py` the code graders (kind, tools, dates, grounded, content, language), `harness.py` the Dataset wiring, `run.py` the runner (real model, JSON reports in git-ignored `evals/reports/`). Nothing there calls a real weather API; `tests/unit/evals/` proves the graders with scripted agents, so run them before trusting a grader.

## Commands

- Install: `uv sync`
- PR-tier checks (what CI runs): `uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run pytest` (the default `-m` already excludes `llm`, `live`, `smoke` and `local`)
- Live Open-Meteo checks, by hand: `uv run pytest -m live`
- Evaluate a model on the golden cases: `uv run python -m evals.run --profile ollama:gemma4:26b --repeat 3` (`--tags`, `--cases` narrow it; `--list` shows the selection without a model). One case end to end as a test: `WEATHER_MODEL=ollama:... uv run pytest -m local`.
- Browser tests (`tests/ui/`, marker `ui`, part of the default run) need Chromium once: `uv run playwright install chromium`. See the page on the fake stream: `python3 -m http.server -d src/weather_api/static 8000`, then open `http://localhost:8000/?source=fake`.
- Ask the agent one question: `uv run weather-agent --model ollama:gemma4:26b --tz Europe/Warsaw --trace "..."`. Local models need the `weather-*` Ollama tags built first from `ollama/*.Modelfile` (see `ollama/README.md`); profiles live in `src/weather_agent/model.py`.
- One test: `uv run pytest tests/unit/weather_core/test_cache.py -k <name>`. Tests in `live`, `llm`, `smoke` or `local` stay deselected by the default `-m` even when named by path, so add `-m live` for those.
- Run the tools without the agent: `uv run weather search|forecast|place ...` (see README); `--json` prints exactly what the agent's tool returns

## Architecture

- **Dependency direction:** `weather_api` → `weather_agent` → `weather_core`. `weather_core` never imports an LLM library.
- **Provider stack:** `tools.py` functions take a `WeatherProvider` (a Protocol in `provider.py`). `OpenMeteoProvider` implements it, and `CachedWeatherProvider` wraps any provider to add TTLs and stale-on-error for 429s and outages (stale forecasts get `stale=True`). The CLI and the service both wrap `OpenMeteoProvider` in it.
- **Cache storage:** entries are JSON strings behind `CacheStore`, so the planned DynamoDB store can replace `InMemoryCacheStore`.
- **Date routing:** `OpenMeteoProvider` picks the forecast or archive API from the requested dates and the injected clock. A range crossing the boundary is an error, not a merge. Archive days have no precipitation probability.
- **Ambiguity:** `summarize_candidates` in `tools.py` decides by code whether a place name is ambiguous, using population ratio. The `note` it returns is guidance for the agent.

## Testing conventions

- Warnings fail the suite (`filterwarnings = ["error"]`), and markers are strict.
- Async tests use `pytest.mark.anyio`. Set markers with a module-level `pytestmark`, e.g. `[pytest.mark.unit, pytest.mark.anyio]`.
- Everything under `tests/unit/weather_core/` is frozen to `FIXTURE_DAY` by an autouse fixture, because forecast/archive routing depends on today and the captured fixtures must keep matching.
- `OpenMeteoProvider` takes `clock` and `sleep` as arguments; use the `no_sleep` fixture to test retries without waiting.

## Rules

- Never send `temperature`, `top_p` or `top_k` to Claude; `tests/security/test_model_request.py` guards this. The rule covers Anthropic models only: local model profiles set temperature and seed explicitly, because Ollama's defaults differ per model.
- The whole HTTP stack is `httpx2`, not `httpx`, so respx can't see it. Mock HTTP with the `mock_http` fixture (`tests/support/mock_http.py`) and pass its `client()` in: `build_model(http_client=...)`, `OpenMeteoProvider(client)`. Fixtures under `tests/fixtures/` are real captured responses; see their README.
- `weather_core` raises only `WeatherError` subclasses, each with a message the agent can act on. Retry only timeouts, connection errors and 5xx; never retry a 429.
- This folder is in iCloud-synced `~/Documents`. The virtualenv lives in `.venv.nosync/` (iCloud skips `*.nosync`) with `.venv` as a symlink; never recreate a plain `.venv` directory here.
- An autouse fixture in `tests/conftest.py` blocks the network for every test not marked `live`, `llm` or `smoke` (local addresses are never blocked), and `ALLOW_MODEL_REQUESTS = False` blocks real model calls except in tests marked `local` or `llm`.
- Agent tools wrap `weather_core.tools` one-to-one (`geo_search_location`, `weather_get_forecast`); put tool logic there, not in the agent, so the CLI and tests can run it without a model.

## Skills for this project

Project-scoped (checked in under `.claude/`):
- `skill-creator`: copied to `.claude/skills/skill-creator/`. Use it to write project skills (e.g. calling the weather API).
- `grill-me`: plugin enabled in `.claude/settings.json` from the `claude-code-skills` marketplace.

For the frontend (phase 3b): the `frontend-design` and `playwright` plugins, and the read-only `ui-reviewer` subagent in `.claude/agents/` (screenshots each avatar state on phone and desktop).

Built into Claude Code (no setup needed):
- `/claude-api`: Claude API / Agent SDK reference. Read it before writing agent code.
- `/run`: launch the app and check a change works.
- `/code-review`, `/simplify`, `/security-review`: review changes before committing.
- `/init`: regenerate this file once there is code.
