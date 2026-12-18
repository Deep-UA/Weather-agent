# WeatherAgent plan

Built from `Weather agent build deploy and testing.md` by a grill-me session. Each decision is locked only once it's confirmed. **Status: all decisions resolved (shared understanding reached, 2026-11-01).**

## Decisions

| # | Decision | Research recommends | Status |
|---|---|---|---|
| 1 | Primary goal | Public portfolio project showing senior QA / LLM-eval work | **locked** |
| 2 | Scope of v1 (which of phases 0–5) | All six phases | **locked**: phases 0–4 + nightly suite |
| 3 | Agent framework | PydanticAI v2 (alt: Anthropic SDK + Tool Runner) | **locked**: PydanticAI v2 |
| 4 | Agent model | Claude Haiku 5.5, thinking disabled | **locked**: Haiku 5.5 for prod and dev; **revised in phase 2**: local open-weight models first, see Changes |
| 5 | Data providers | Open-Meteo primary; OWM fallback; IMGW warnings optional | **locked**: Open-Meteo only, provider interface |
| 6 | Open-Meteo licence for a portfolio | Unresolved: ask Open-Meteo | **locked**: no email, rely on no-ads/no-paywall terms |
| 7 | MCP wrapper | Thin FastMCP wrapper, optional | **locked**: deferred to v2 |
| 8 | UI | Hand-written static page served by FastAPI | **locked**: one hand-written page, plain JS, plain-text answers; **revised (2026-12-09)**: phase 3b frontend with an avatar and buttons, still no build step, see Changes |
| 9 | Hosting | Lambda container + LWA + Function URL streaming, EU region | **locked**: Lambda + LWA + Function URL |
| 10 | AWS account and region | Paid-plan account; region to confirm | **locked**: existing account, eu-central-1 |
| 11 | Repo visibility | Public (free Actions minutes) | **locked**: public from first commit |
| 12 | Observability backend | Langfuse Hobby EU (+ CloudWatch) | **locked**: Langfuse Hobby EU + CloudWatch |
| 13 | Judge model | gpt-6-luna, escalate to Sonnet 5.5 | **deferred to v2** (follows from Q2); **revised in phase 2**: code graders plus an LLM judge, see Changes |
| 14 | Test stack breadth for v1 | Full list (respx … Allure) | **locked**: pure pytest, trimmed list |

## Answers

**Q1 Goal:** public portfolio project showing senior QA and LLM-evaluation skills, not a product. A few friends will also use it.
- Friends' use stays non-commercial (no ads, no paywall), so it still fits Open-Meteo's free tier.
- Real friend traffic is a source of transcripts for the golden dataset and judge calibration.
- Rate limits must allow a handful of real users, not just demo clicks.

**Q2 Scope of v1:** phases 0–4, plus the nightly regression suite from phase 5.
- In v1: working agent, the full zero-cost PR tier, the deployed streaming URL with automatic alias rollback, and nightly real-model regression tests (≈60 cases × 3 trials, pass^3 gate on critical cases) plus the live weather-API drift job.
- Deferred to v2, after a few weeks of friends' use: judge calibration, simulated users, cross-provider matrix, promptfoo/garak red-teaming, Locust load tests, Langfuse online judges.

**Q3 Agent framework:** PydanticAI v2, major version pinned.
- Its test kit (`TestModel`, `FunctionModel`, `ALLOW_MODEL_REQUESTS = False`, `capture_run_messages()`) carries the zero-cost PR tier.
- Phase 0 adds a test that no request to a Claude model carries `temperature`, `top_p` or `top_k`.

**Q4 Agent model:** Claude Haiku 5.5, thinking disabled, for production and development.
- Prompt caching on the system prompt and tool definitions.
- No Groq in v1; other providers arrive with the v2 cross-provider matrix.
- Runs in a dedicated Anthropic workspace with a $5–10 monthly spend cap.

**Q5 Data providers:** Open-Meteo only in v1 (forecast, archive, geocoding), behind a provider interface.
- Cache geocoding for days and forecasts for 15–60 minutes. On HTTP 429, serve from cache or say fresh data is unavailable; never retry in a loop.
- OpenWeatherMap fallback and the IMGW warnings tool move to v2.

**Q6 Open-Meteo licence:** no email to Open-Meteo. Use is a portfolio demo plus about two occasional users, no ads, no paywall, which matches the terms' non-commercial example.
- Required anyway (CC BY 4.0): visible "Weather data by Open-Meteo.com" link, and "Location data based on GeoNames" next to geocoded places. Added to phase 3.

**Q7 MCP wrapper:** deferred to v2.
- All weather functions live in `src/weather_core/` with no LLM code; the agent uses them as in-process tools, so a FastMCP wrapper is a small separate addition later.

**Q8 UI:** a single hand-written `index.html` with plain JavaScript and no build step, served by FastAPI.
- `data-testid` hooks on elements; `data-status="done"` when the stream ends.
- Reads `/chat/stream` with `fetch()` and parses SSE itself (`EventSource` can't POST).
- Answers rendered as plain text (`textContent`), no Markdown in v1. The Playwright XSS test still runs.

**Q9 Hosting:** AWS Lambda container image + Lambda Web Adapter + Function URL (`RESPONSE_STREAM`, `AuthType NONE`). No API Gateway, no CloudFront.
- Reserved concurrency 2–5.
- Stream handler checks `request.is_disconnected()` and cancels the LLM call.
- Keep imports light, because container INIT time is billed.

**Q10a AWS account:** the user's existing (older) AWS account, not a dedicated one.
- Accounts created before July 2025 aren't on the six-month Free plan, so it won't auto-close.
- Because the account is shared with other work: scope the GitHub OIDC deploy role to this stack's resources only (name prefix), tag every resource `project=weather-agent` and activate it as a cost-allocation tag, and set an AWS Budgets alert.

**Q10b AWS region:** eu-central-1 (Frankfurt).
- Phase 4 starts with a one-function test deployment that confirms Function URL streaming works there, before any real infrastructure code.

**Q11 Repo visibility:** public from the first commit.
- Eval jobs skip fork PRs (forks get no secrets); deploy via OIDC, no stored AWS keys.
- Cassettes use `filter_headers`; a CI check fails on any key-shaped string in committed files.
- IAM trust policy matches the post-15-July-2026 OIDC subject format (`repo:owner@<id>/repo@<id>:...`).

**Q12 Observability:** OpenTelemetry (built into PydanticAI, version pinned) → Langfuse Cloud Hobby, EU region, from v1. CloudWatch alarms on `Errors`, `Throttles`, p95 `Duration`, `ConcurrentExecutions`, plus EMF token and cost metrics.
- Hobby keeps data 30 days: a weekly export copies useful traces into `evals/datasets/`.
- `/chat` returns the trace ID so later feedback can attach to it.

**Q13 Judge model:** not needed in v1, since Q2 deferred LLM judges. Starting point for v2 stays gpt-6-luna (cheap, different family), escalating to Sonnet 5.5 only if calibration falls short.

**Q14 v1 test stack:** pure pytest, no pytest-bdd.
- PR tier: pytest markers (`unit`, `api`, `ui`, `security`, `llm`, `live`, `smoke`), `--block-network`, respx, pytest-recording, time-machine, inline-snapshot, Schemathesis (`from_asgi`), httpx-sse, Playwright + axe, grounding-grader self-tests. Behaviour-class cases (answer, clarify, refuse, explain limit, error) are plain parametrized pytest tests.
- Nightly: Pydantic Evals with code graders.
- Reports: Allure plus a `$GITHUB_STEP_SUMMARY` table.
- Deferred to v2: toxiproxy (v1 uses respx-injected timeouts and delays), DeepEval simulator, promptfoo, garak, Locust.

## v1 build plan

| Phase | Build | Tests added | Exit criterion |
|---|---|---|---|
| 0. Foundations | Public GitHub repo, uv, Python 3.13, ruff/mypy, pytest markers, PR workflow; dedicated Anthropic workspace with $5–10 cap | Skeleton tests, `--block-network` default, key-leak check, "no `temperature`/`top_p`/`top_k` sent" test | Green PR pipeline |
| 1. Weather core | `weather_core`: Open-Meteo geocode/forecast/archive clients behind a provider interface, pydantic models, WMO mapping, cache (geocode days, forecast 15–60 min), 429 → cache or explain | Unit tests, respx failure fixtures (empty, Springfield, 400 beyond horizon, timeout, 429), frozen-clock date resolution | Every documented Open-Meteo error shape handled without a stack trace |
| 2. Agent | PydanticAI v2 agent behind a model-profile registry (local Ollama models first: qwen3:4b, granite4.2:8b, gemma4:26b; Haiku 5.5 as baseline), two tools, injected clock and provider, structured `{kind, text}` output, disambiguation policy, ~5-step cap; OTel → Langfuse Hobby EU tracing for local runs and experiments | Fake-model wiring tests, scripted multi-turn, code graders + self-tests, LLM judge + calibration set, golden dataset v0 (20–30 cases), model × thinking matrix run locally | A comparison report across models; regression cases pass^3 locally on the chosen model |
| 3a. Service | FastAPI `/health`, `/chat`, `/chat/stream`; Open-Meteo and GeoNames attribution in responses; rate limits sized for a few real users; input, token and tool-call caps; trace ID in responses (Langfuse tracing itself arrives in phase 2) | API tests, Schemathesis, httpx-sse, security suite (canary, tool-output injection, SSRF, cost drain, bad timezone strings), behaviour-class tests | Streaming API contract fixed and covered |
| 3b. Frontend | Static page, no build step (`index.html`, `app.css`, `app.js`, `assets/`) served by FastAPI: cloud avatar whose state follows `kind` (`idle`, `thinking`, `answer`, `clarify`, `limit`/`refuse`, `error`; `data-avatar-state`), quick-ask buttons (Now, Tomorrow, Weekend, Week), New chat, Stop (cancels the stream); plain-text answers (`textContent`), `data-testid`, `data-status`; CSS design tokens, mobile layout, `prefers-reduced-motion`; WebP avatar ≤ ~150 KB per state; visible Open-Meteo and GeoNames attribution. Built first against `fake-stream.js` replaying recorded SSE events | Playwright (each avatar state on the fake stream, buttons, Stop mid-stream, phone and desktop), axe with zero violations per state, Chromium-only screenshot comparison per state, XSS and "answer never reaches `innerHTML`" tests, asset-size budget (page ≤ ~500 KB) | Every avatar state shows from a real stream; PR tier complete and under 5 minutes |
| 4. Deploy | Spike: confirm Function URL streaming in eu-central-1. Then multi-stage uv Dockerfile with LWA, IaC stack, Function URL `RESPONSE_STREAM` + `AuthType NONE`, reserved concurrency 2–5, DynamoDB cache and rate limits, OIDC role scoped to the stack (new subject format), `project=weather-agent` tags, Budgets, CloudWatch alarms; disconnect cancels the LLM call | Post-deploy smoke with automatic alias rollback | Public URL streams answers; a forced smoke failure rolls back |
| 5a. Nightly | Nightly workflow: ≈60 cases × 3 trials on Haiku 5.5 with code graders; live Open-Meteo drift job; weekly Langfuse trace export into `evals/datasets/` | Real-model regression suite, drift checks | pass^3 = 100% on critical cases; drift opens an issue |

## Deferred to v2

LLM judges and their calibration (start with gpt-6-luna), simulated users, cross-provider matrix, promptfoo/garak red-teaming, Locust load tests, toxiproxy, Langfuse online judges and feedback, MCP wrapper, OpenWeatherMap fallback, IMGW warnings tool, Markdown rendering in the UI.

## Still to decide when the phase arrives

- Infrastructure-as-code tool for phase 4 (SAM or CDK).
- **Which model goes to production** (decide at the end of phase 2, from the comparison). Lambda can't run Ollama, so a local winner means either a hosted model for the deploy or reshaping phase 4.
- **Phase 2 judge model:** which local model judges, how to avoid it grading its own family, and the size of the hand-labelled calibration set.

## Changes during the build

- **Phase 1, test stack (Q14):** respx replaced by `tests/support/mock_http.py`, a small route-matching mock on `httpx2.MockTransport`. The Anthropic SDK 2.x, PydanticAI 2.64 and `weather_core` all use `httpx2`, and respx only patches `httpx`. The mock keeps respx's two guarantees: unmatched requests fail, and uncalled routes fail at teardown. vcrpy 9.4 supports `httpx2` natively, so phase 2 cassettes stay on pytest-recording.
- **Phase 1, scope:** the nightly drift job stays in phase 5a, as the v1 build plan says.
- **Phase 2, goal (2026-12-08):** the phase is reshaped around learning to test LLMs. The agent runs on swappable local open-weight models (Ollama 0.40: `qwen3:4b`, `granite4.2:8b`, `gemma4:26b`), graded and compared to find the best model for this task. Production model and deploy: decided at the end of phase 2.
- **Phase 2, design (grill 2026-12-08):**
  - Q1 output: structured `{kind: answer|clarify|refuse|limit|error, text}`; grounding data comes from the tool results in `capture_run_messages()`, never from what the model reports.
  - Q2 dates: relative dates are anchored on the user's local time.
  - Q3 date source: the client sends only an IANA timezone; the server derives the local date from the injected clock; missing or invalid → UTC, and the answer states the date used. Bad timezone strings go in the security suite.
- **Phase 2, model registry:** `model.py` stays the one place models are defined, now as named profiles selected by `WEATHER_MODEL` (e.g. `ollama:qwen3:4b`). A profile sets thinking (qwen3:4b can't turn it off), structured-output mode (tool, native or prompted), context length, and for local models explicit temperature and seed, because Ollama's defaults differ per model. The no-`temperature`/`top_p`/`top_k` guard applies to Anthropic profiles only. Needs `pydantic-ai-slim[openai]`; check first whether the openai SDK uses `httpx` or `httpx2` (for `mock_http`) and that `num_ctx` reaches Ollama.
- **Phase 2, evaluation:** comparisons hold the world fixed (captured Open-Meteo fixtures, frozen clock) so the model is the only variable. Matrix: model × thinking × golden cases, k≥3 trials. Metrics: `kind` accuracy, valid tool arguments, correct dates, grounding, steps, latency (cold load reported separately) and tokens, pass^k. Models run one at a time (24 GB RAM). Graders: code graders plus an LLM judge calibrated against hand labels (Q13 brought forward from v2).
- **Phase 2, observability (2026-12-08):** Langfuse (Q12) moves from phase 3 to phase 2. PydanticAI's built-in OpenTelemetry sends each run to Langfuse Hobby EU, which shows latency per step, tokens and tool calls. Golden cases become a Langfuse dataset; each model × thinking run is an experiment, so models compare side by side. Grader results (code and judge) attach as scores. Pass/fail (pass^k, latency thresholds) stays in our own pytest code; Langfuse only displays. Export is off unless Langfuse keys are set, so the PR tier sends nothing; the `local` tier's network guard must also allow the Langfuse host when export is on.
- **Phase 2, local-model findings (step 1, 2026-12-09):**
  - Ollama's OpenAI endpoint ignores `num_ctx` in a request and runs a 4096-token context, which would silently cut the prompt. Each local profile points at a `weather-*` tag built from `ollama/*.Modelfile` with `num_ctx 16384`; a unit test checks every tag has a Modelfile with at least 8192.
  - PydanticAI drops its unified `thinking` setting for Ollama, so thinking on/off sent identical requests. Profiles now send `reasoning_effort` (`"none"` turns thinking off for gemma4 and granite). `tests/security/test_local_model_request.py` compares what is on the wire, and failed when the old code was put back.
  - qwen3:4b can't turn thinking off: with `reasoning_effort: "none"` it writes its reasoning into the answer. It runs with thinking on only. granite4.2:8b (tag `ibm/granite4.2:8b`) and gemma4:26b switch thinking on and off, so each has two profiles.
  - First real run (qwen3:4b, Puławy tomorrow, ~140 s): it passed the inflected name "Пулавах" to the geocoder, got no match and asked the user instead of retrying. An instruction to search the dictionary form and try one other spelling fixed it; the case belongs in the golden dataset.
  - Agent tools return a `ToolFailure` for rate limits and outages (so the model reports it and doesn't loop) and raise `ModelRetry` for invalid arguments. In PydanticAI 2.64 a `ModelRetry` shows up in the messages as a `ToolReturnPart` with `retry` set, not a `RetryPromptPart`.
- **Phase 2, step 2 (2026-12-09):** `evals/` holds a frozen world, 18 golden cases (target 20–30), four code graders (`kind`, `tools`, `dates`, `grounded`) and the Pydantic Evals Dataset (`pydantic-evals==2.64.0` in the dev group, pinned to match PydanticAI; `evaluate(..., repeat=k)` gives the k trials for pass^k). Graders are proved with scripted agents: an oracle passes every case, and each faulty variation fails exactly the grader meant to catch it.
  - Grounding v0 asks only that each number in an answer appears in a fetched forecast (latitude, longitude, weather code and population excluded; dates, times and the user's own numbers allowed). It doesn't check that a number belongs to the right day, and a test says so. World numbers are never whole and differ day to day, so an invented number is unlikely to match.
  - Still to do: golden cases up to 20–30, the matrix run (step 3), the LLM judge, Langfuse. Before the matrix: qwen3:4b took 138–162 s per question, so 25 cases × k=3 × 5 profiles is hours; agree a budget first, and count `max_tokens` truncation under thinking as its own failure.
- **Phase 2, test tier:** new `local` marker, deselected by default like `llm`; it allows only localhost and real model requests. CI keeps `TestModel`/`FunctionModel` only.
- **Phase 3b, frontend (2026-12-09):** Dmytro wants a good-looking page with an avatar and a few buttons, as its own phase. Phase 3 splits into 3a (service and streaming API) and 3b (frontend), so the page builds on a fixed API contract; a static mock-up on `fake-stream.js` can start while phase 2 runs.
  - Q8 revised: still no build step and plain JS (Preact + Vite was considered and rejected: Node in CI and Docker for little gain), but several static files instead of one page, a cloud avatar and buttons. Answers stay plain text; Markdown stays in v2.
  - The avatar's state is driven by the structured `kind`, so the page shows what the graders check, and tests read it from `data-avatar-state`.
  - Tooling: `frontend-design` (Anthropic) and `playwright` (Microsoft MCP) plugins, plus a read-only `ui-reviewer` subagent in `.claude/agents/` that screenshots phone and desktop for each avatar state and runs axe.
  - Avatar art: the current draft (`Gemini_Generated_Image_*.png`, 7.8 MB, untracked) looks close to an existing film character and shows branded sneakers; regenerate a distinct character before it goes into the public repo.
  - As built (2026-12-11): the page uses a hand-drawn inline SVG cloud as a placeholder, and the Gemini draft is gone from the folder. Still open: keep the SVG or commission distinct art (then WebP ≤ ~150 KB per state, as the build plan says).
- **Ukrainian replies through DeepL (2026-12-10):** small local models invent words in Ukrainian, so for a clearly Ukrainian question the agent answers in English (`AgentDeps.reply_in_english`) and `weather_api/translation.py` translates the reply with DeepL (`DEEPL_API_KEY`, optional; the key stays out of the repo). Tried first on 24 hand-written replies: median 0.53 s, natural Ukrainian, numbers kept (dates and separators get reformatted, so the check compares digit groups, not strings). A failed call, or a translation that loses a number, sends the English reply instead; 429 is never retried. Scope is Ukrainian only, the one pair tried; other languages still go to the agent. Merged with the reply-language work (place-name rule and hint, one detector `detect_language`; no hint when a translator writes the reply). Its language grader and Cyrillic golden cases were dropped from `evals/`: with a translator the agent answers in English, so they would fail a correct run. Open: evals run without the translator; add a mode for it, and a numbers grader.
- **Phase 2, step 3 runner (2026-12-17):** `uv run python -m evals.run` runs the golden cases on one or more profiles (`--profile`, repeatable), k trials each (`--repeat`, default 3), optionally narrowed by `--tags` or `--cases`. Cases run one at a time (`max_concurrency=1`) so local models don't compete for RAM and timings stay comparable. Per case: pass^k (all k trials pass every grader), trials passed, each failing grader with its reasons, errors (a trial that raised counts as failed), median seconds, mean cost metrics. A response that stopped at `max_tokens` is counted as `truncated`, its own failure kind. Reports go to git-ignored `evals/reports/` as JSON with the commit, one file per profile. The `local` marker is registered and deselected by default; tests marked `local` or `llm` may call a real model, and `local` keeps the network guard (only localhost is reachable). One `local` test runs a case end to end on `WEATHER_MODEL`. Reports keep each trial's reply and tool calls, so a failure can be read without a rerun.
  - Pilot (2026-12-17, gemma4:26b, 3 cases × 1, 63 s): `tomorrow_english` and `ambiguous_place` passed; `follow_up_day_after` failed `tools` and `grounded` twice out of two tries: it answered "and the day after?" with invented temperatures and never called the forecast tool. The first case's 48 s includes loading the model. Note: `dates` passes when no forecast was fetched, so its rate alone overstates a model.
  - All five local profiles, same 3 cases × 1: qwen3:4b, granite4.2:8b+thinking and gemma4:26b+thinking 3/3 (median 289, 220 and 74 s per question); gemma4:26b 2/3 (invented the follow-up again); granite4.2:8b 1/3 (asked for two days instead of one, twice; on the follow-up it likely took the minimum from the wrong day, which grounding v0 can't see). Three models answered an English question about Puławy in Polish (the place-name language rule).
- **Follow-ups need a fresh forecast (2026-12-17):** the instructions gain a "Follow-up questions" section (earlier replies are not weather data; a follow-up takes the missing place or day from the earlier question and looks the weather up again) and an exact-days rule ("tomorrow" is one day). In code, an output validator sends an `answer` back to the model (`ModelRetry`) when no forecast returned data after the user's latest message; when retries run out, `ask()` returns an `error` reply instead of raising. The grader self-tests build the agent with `guard_answers=False`, so they still prove the graders catch an invented answer on their own. After code review: the guard fires only on answers with a digit ("You're welcome" needs no forecast); the reply gets two output retries (tools keep one) so the guard doesn't use up the only fix; a run that gives up keeps the cause in `AgentResult.failure`, logged and written to eval reports. In eval runs with the guard on, an invented answer now shows as a `kind` failure (stock `error` reply) rather than a `grounded` one.
- **Polish through DeepL, and a language grader (2026-12-17, Dmytro):** a Polish question, or a place name with a Polish letter (ą ć ę ł ń ó ś ź ż) even inside an English question ("What's the weather in Puławy?"), gets an English run and a DeepL translation into Polish, like Ukrainian. "Warsaw" or "Krakow" without a Polish letter stays English. Any Cyrillic still goes to Ukrainian. Without a DeepL key the agent gets a "Odpowiedz po polsku." hint. `weather_agent.agent.translation_target` decides, for the service and for `evals/`, whose harness now builds the deps as the service with a translator would. New grader `language`: the agent's own reply must be English when the service translates it, else the question's language; text too short to tell passes. This replaces the earlier dropped language grader.
- **An answer must give the weather (2026-12-17, Dmytro):** the before/after run showed gemma4:26b fetching the Kraków forecast for "What about Kraków?" and then answering "I will continue to provide weather information as requested." (4 of 5 trials); every grader passed it, because `grounded` passes text with no numbers. `weather_agent.agent.mentions_weather` says whether a text gives any weather: a number, or a weather word stem (English, Polish, Ukrainian, Russian; "weather" itself does not count). The guard now also sends an `answer` back (`NO_WEATHER_IN_ANSWER`) when a forecast was fetched in this turn but the text gives no weather; an answer without a forecast and without numbers ("You're welcome") still passes. New grader `content`: an `answer` in a case that expects a forecast, or after one was fetched, must mention the weather. It checks that something was said, not that it is right; `grounded` checks the numbers.
- **Dates from a calendar, coordinates from the search (2026-12-18, Dmytro):** the overnight run (all 5 local profiles, 21 cases × 3) left granite4.2:8b with two failures. On "And the day after?" it asked for tomorrow again, so the prompt's last part now lists the user's next 8 days, the first three labelled today, tomorrow and the day after tomorrow; the instructions say to take dates from it and not count, that "the day after" a question about tomorrow is the day after tomorrow, and to name the date of each day in the reply (so a follow-up has an anchor in the history). On "next 3 days" it quoted Kraków's coordinates from the search, which `grounded` called invented: a number with 3 or more decimals that equals a searched coordinate now counts as grounded, while "51.4 degrees" still fails. The instructions also say not to put coordinates in the reply.
- **Phase 2 grill Q4, conversation history (resolved 2026-12-17):** the client sends only text turns (at most 10, 2,000 characters each); the service turns them into plain-text messages for the model (`weather_agent.agent.history_messages`), never tool calls or results, so the model looks the weather up again instead of reusing old numbers and a client can't forge a tool result. A user turn counts only when a reply follows it. Until then `/chat` accepted `history` but dropped it, so the answer to a clarifying question ("Which place?" → "Kraków") reached the agent with no context. `AgentResult.messages` holds only the current turn, so graders and metrics never count an earlier one. Three multi-turn golden cases (`multi_turn` tag) bring the dataset to 21; the earlier answer in them has numbers in no forecast, so repeating it fails grounding.

## Progress

- **Phase 0:** done. Pushed to github.com/Deep-UA/Weather-agent; the PR workflow is green on `7316d70` (about 40 s). Actions are pinned to release commit SHAs.
- **Phase 1:** done. `weather_core`: Open-Meteo geocoding, forecast and archive behind `WeatherProvider`; typed errors; bounded retries on timeouts and 5xx only; TTL cache with stale-on-error for 429s and outages. `weather_core.tools` holds the two tool functions the agent will wrap (`geo_search_location` with a deterministic ambiguity rule, `weather_get_forecast`), runnable by hand through the `weather` CLI. Mocked tests use real captured responses; `uv run pytest -m live` runs 12 checks against the real API.
- **Phase 2:** steps 1 (agent skeleton on model profiles) and 2 (frozen world, golden cases, code graders) done; conversation history added 2026-12-17 (21 golden cases); eval runner added 2026-12-17. Next: a pilot run on one model, then Langfuse, the full matrix and the LLM judge.
- **Phase 3a:** service done (PR #31): `/health`, `/chat`, `/chat/stream`, attribution, rate limit, one model slot with a queue, run timeout, trace IDs, run logging (PR #32), DeepL translation for Ukrainian (PRs #35, #36). Not built yet from the 3a test list: Schemathesis and the security suite (canary, tool-output injection).
- **Phase 3b:** chat page done (PR #31) with an SVG placeholder avatar; final avatar art open.
