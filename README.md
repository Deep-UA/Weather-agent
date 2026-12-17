# Weather agent

A weather assistant built to show how to test an LLM agent properly: a PydanticAI agent that runs on local
open-weight models through Ollama (Claude Haiku 5.5 is the baseline), with weather data from [Open-Meteo](https://open-meteo.com/). Weather answers are full of checkable numbers, so
most of the test suite can grade the agent with plain code instead of an LLM judge.

The design and the build phases are in [research/plan.md](research/plan.md).

## Status

| Phase | State |
|---|---|
| 0. Foundations: uv project, strict lint and types, zero-token PR checks | Done |
| 1. `weather_core`: Open-Meteo client, caching, failure handling, CLI | Done |
| 2. The agent: swappable local models, frozen eval world, golden cases, code graders | In progress (matrix run, LLM judge and Langfuse to do) |
| 3. FastAPI service and chat page | Done (the avatar is a placeholder) |
| 4. Deploy to AWS Lambda | Planned |
| 5a. Nightly real-model regression suite | Planned |

## Setup

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.13 and every dependency:

```bash
uv sync
```

## Run the tools by hand

`weather_core` has no LLM code. The `weather` command runs the same two functions the agent's tools will call,
against the live Open-Meteo API:

```bash
uv run weather search Springfield                  # geo_search_location: candidates + ambiguity check
uv run weather forecast --lat 52.2298 --lon 21.0118 --days 3
uv run weather place Kraków --days 2 --units imperial
uv run weather place Springfield --pick 2          # choose a candidate when the name is ambiguous
uv run weather place Warszawa --json               # exactly what the agent's tool returns
```

Dates default to today at the place; set them with `--start` and `--end` (`YYYY-MM-DD`) or `--days`. Forecasts
reach 16 days ahead; older dates come from the archive, back to 1940.

Exit codes: `0` success, `1` weather-data error (one line on stderr), `2` usage error, `3` no match or an
ambiguous place.

## Run the agent by hand

The agent runs on local models through [Ollama](https://ollama.com/). Install Ollama, then pull the base models and
build the `weather-*` tags once (they give each model a 16k context; see [ollama/README.md](ollama/README.md)):

```bash
ollama pull qwen3:4b && ollama pull ibm/granite4.2:8b && ollama pull gemma4:26b
for f in ollama/*.Modelfile; do ollama create "weather-$(basename "$f" .Modelfile | sed 's/-\([^-]*\)$/:\1/')" -f "$f"; done
```

Ask one question from the terminal. The first answer is slower while the model loads (about 40 s for
`granite4.2:8b`, over 2 minutes for `qwen3:4b`):

```bash
uv run weather-agent --tz Europe/Warsaw "What's the weather in Puławy tomorrow?"
uv run weather-agent --model ollama:gemma4:26b --trace "Weather in Springfield?"   # also print each tool call
```

`--model` takes a profile name from `src/weather_agent/model.py`; without it the agent uses `WEATHER_MODEL`, then
`ollama:granite4.2:8b`. `--tz` is your IANA timezone, so "tomorrow" means your tomorrow.

Run the chat service and its page:

```bash
uv run uvicorn weather_api.app:create_app --factory --host 127.0.0.1 --port 8000
WEATHER_MODEL=ollama:gemma4:26b uv run uvicorn weather_api.app:create_app --factory   # another model
```

Open <http://127.0.0.1:8000>. The API is `GET /health`, `POST /chat` and `POST /chat/stream` (server-sent events;
see the top of `src/weather_api/app.py` for the event contract). Limits: 10 requests per minute per client, one
answer at a time (up to 4 running or waiting, then HTTP 503), and 300 seconds per answer. Behind a proxy, add
`--proxy-headers --forwarded-allow-ips=<proxy address>` so the limit counts real clients.

Every finished answer writes one line to the server's output, so you can see how long it took:

```text
run finished kind=answer model=ollama:granite4.2:8b seconds=36.6 waited=0.0 tool_calls=2 trace=<id>
```

`seconds` is the model run, `waited` the time spent queued for the model, and `trace` the same ID the response
carries in its `x-trace-id` header. Failures and timeouts are logged with the trace ID too.

Ukrainian answers can go through DeepL: small local models write poor Ukrainian, so with a DeepL key the agent
answers a Ukrainian question in English and DeepL translates the reply. Without a key the agent answers in
Ukrainian itself; if DeepL fails or drops a number, the English reply is sent. Only the reply text goes to DeepL,
not the question. Other languages are not translated.

Put the key in `.env` (copy `.env.example`; git ignores the file) or in the shell's environment, which wins over
the file. The service reads only `DEEPL_API_KEY` from `.env` and never logs it. Nothing else is needed:

```bash
uv run uvicorn weather_api.app:create_app --factory
```

To look at the page without a model, serve the static folder and use the recorded events:
`python3 -m http.server -d src/weather_api/static 8000`, then open `http://localhost:8000/?source=fake`.

## Tests

```bash
uv run pytest                 # zero-token tier: no network, no model; what PR CI runs
uv run pytest -m live         # against the real Open-Meteo API (needs internet)
uv run pytest -m local        # one golden case end to end on WEATHER_MODEL (needs Ollama)
```

The default run blocks all network access and real model requests. Tests marked `live`, `llm`, `smoke` or
`local` are excluded unless you select them with `-m`. Full PR checks, as CI runs them:

```bash
uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run pytest
```

## Evaluate a model

`evals/` grades the agent on the golden cases over a frozen world: a fixed clock and made-up but fixed
forecasts, so the model is the only thing that changes between runs. The runner calls the real model and
nothing else:

```bash
uv run python -m evals.run --list                                   # the cases that would run; no model
uv run python -m evals.run --profile ollama:gemma4:26b --repeat 3     # every case, 3 trials each
uv run python -m evals.run --profile anthropic:haiku --tags multi_turn
uv run python -m evals.run --profile ollama:qwen3:4b --cases tomorrow_english --repeat 1
```

It prints a table (pass^k per case, which grader failed, median seconds) and writes the full report as JSON
to `evals/reports/`. A case passes pass^k only when all k trials pass every grader. Repeat `--profile` to run
several models one after another; they never run at the same time.

## Data and attribution

Weather data by [Open-Meteo.com](https://open-meteo.com/) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
Location data based on [GeoNames](https://www.geonames.org/). This project uses Open-Meteo's free,
non-commercial tier.
