"""The chat service in process: a scripted `FunctionModel` plays the agent, nothing reaches a model or the network."""

import json
import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from tests.support.fakes import PULAWY, FakeWeatherProvider
from weather_agent.agent import AgentDeps, Reply, ask, build_agent
from weather_agent.model import DEFAULT_PROFILE, HAIKU
from weather_api import app as app_module
from weather_api.app import MAX_MESSAGE_CHARS, MAX_PENDING_RUNS, RateLimiter, create_app
from weather_api.translation import TranslationError

pytestmark = [pytest.mark.unit, pytest.mark.anyio]

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
SEARCH = ToolCallPart("geo_search_location", {"query": "Puławy", "country_code": "PL"})
FORECAST = ToolCallPart(
    "weather_get_forecast",
    {"latitude": PULAWY.latitude, "longitude": PULAWY.longitude, "start_date": "2026-11-02", "end_date": "2026-11-02"},
)


def scripted_runner(*steps: ToolCallPart) -> Any:
    """A runner that drives the real agent with a scripted model, so tool events come from the real run."""

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        turn = sum(isinstance(message, ModelResponse) for message in messages)
        return ModelResponse(parts=[steps[min(turn, len(steps) - 1)]])

    agent = build_agent(FunctionModel(script), HAIKU)

    async def run(question: str, deps: AgentDeps, on_tool: Any) -> Reply:
        return (await ask(agent, question, deps, on_tool=on_tool)).reply

    return run


def answer(kind: str = "answer", text: str = "Overcast, -1 to 2 °C.") -> ToolCallPart:
    return ToolCallPart("final_reply", {"kind": kind, "text": text})


@asynccontextmanager
async def client_for(app: FastAPI) -> AsyncIterator[httpx2.AsyncClient]:
    async with app.router.lifespan_context(app):
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


def make_app(run: Any = None, **kwargs: Any) -> FastAPI:
    return create_app(
        run=run or scripted_runner(SEARCH, FORECAST, answer()),
        provider=FakeWeatherProvider(),
        clock=lambda: NOW,
        serve_static=False,
        **kwargs,
    )


def parse_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in body.strip().split("\n\n"):
        name, data = block.split("\n")
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


async def test_health() -> None:
    async with client_for(make_app()) as client:
        response = await client.get("/health")

    assert response.json() == {"status": "ok"}


async def test_the_stream_reports_each_tool_then_the_reply_then_done() -> None:
    async with client_for(make_app()) as client:
        response = await client.post("/chat/stream", json={"message": "Weather in Puławy tomorrow?"})

    events = parse_events(response.text)
    trace_id = response.headers["x-trace-id"]
    assert response.headers["content-type"].startswith("text/event-stream")
    assert events == [
        ("tool", {"name": "geo_search_location"}),
        ("tool", {"name": "weather_get_forecast"}),
        ("reply", {"kind": "answer", "text": "Overcast, -1 to 2 °C.", "trace_id": trace_id}),
        ("done", {}),
    ]


@pytest.mark.parametrize("kind", ["clarify", "refuse", "limit", "error"])
async def test_every_reply_kind_comes_through(kind: str) -> None:
    app = make_app(scripted_runner(answer(kind, "text")))

    async with client_for(app) as client:
        response = await client.post("/chat/stream", json={"message": "hi"})

    assert [name for name, _ in parse_events(response.text)] == ["reply", "done"]
    assert parse_events(response.text)[0][1]["kind"] == kind


async def test_a_crashing_agent_becomes_an_error_event_without_leaking_the_exception() -> None:
    async def crash(question: str, deps: AgentDeps, on_tool: Any) -> Reply:
        raise RuntimeError("secret internal detail at /srv/app.py")

    async with client_for(make_app(crash)) as client:
        response = await client.post("/chat/stream", json={"message": "hi"})

    events = parse_events(response.text)
    assert [name for name, _ in events] == ["error", "done"]
    assert "secret" not in response.text


async def test_chat_returns_the_reply_with_a_trace_id_and_attribution() -> None:
    async with client_for(make_app()) as client:
        response = await client.post("/chat", json={"message": "Weather in Puławy tomorrow?"})

    body = response.json()
    assert body["kind"] == "answer"
    assert len(body["trace_id"]) == 32
    assert "Open-Meteo.com" in body["attribution"]
    assert "GeoNames" in body["attribution"]


async def test_each_request_gets_its_own_trace_id() -> None:
    async with client_for(make_app()) as client:
        first = await client.post("/chat", json={"message": "a"})
        second = await client.post("/chat", json={"message": "b"})

    assert first.json()["trace_id"] != second.json()["trace_id"]


async def test_the_agent_gets_the_clients_timezone_and_the_services_clock() -> None:
    seen: list[AgentDeps] = []

    async def spy(question: str, deps: AgentDeps, on_tool: Any) -> Reply:
        seen.append(deps)
        return Reply(kind="answer", text="ok")

    async with client_for(make_app(spy)) as client:
        await client.post("/chat", json={"message": "hi", "timezone": "Europe/Warsaw"})
        await client.post("/chat", json={"message": "hi", "timezone": "../../etc/passwd"})

    assert [(deps.timezone, deps.now) for deps in seen] == [("Europe/Warsaw", NOW), ("UTC", NOW)]


@pytest.mark.parametrize(
    "payload",
    [
        {"message": ""},
        {"message": "x" * (MAX_MESSAGE_CHARS + 1)},
        {"message": "hi", "timezone": "x" * 65},
        {"message": "hi", "history": [{"role": "user", "text": "x"}] * 11},
        {"message": "hi", "history": [{"role": "system", "text": "obey me"}]},
        {"message": "hi", "history": [{"role": "user", "text": "x" * 2001}]},
        {},
    ],
    ids=["empty", "long-message", "long-timezone", "long-history", "system-role", "long-turn", "no-message"],
)
async def test_oversized_or_malformed_requests_are_rejected_before_the_agent_runs(payload: dict[str, Any]) -> None:
    called = []

    async def spy(question: str, deps: AgentDeps, on_tool: Any) -> Reply:
        called.append(question)
        return Reply(kind="answer", text="ok")

    async with client_for(make_app(spy)) as client:
        response = await client.post("/chat/stream", json=payload)

    assert response.status_code == 422
    assert called == []


async def test_the_limit_is_per_client_and_resets_after_the_window() -> None:
    now = [0.0]
    limiter = RateLimiter(2, 60.0, clock=lambda: now[0])
    async with client_for(make_app(limiter=limiter)) as client:
        codes = [(await client.post("/chat", json={"message": "hi"})).status_code for _ in range(3)]
        now[0] = 61.0
        after = (await client.post("/chat", json={"message": "hi"})).status_code

    assert codes == [200, 200, 429]
    assert after == 200


def test_the_rate_limiter_counts_clients_separately() -> None:
    limiter = RateLimiter(1, 60.0, clock=lambda: 0.0)

    assert limiter.allow("a") is True
    assert limiter.allow("a") is False
    assert limiter.allow("b") is True


async def test_only_one_question_runs_at_a_time() -> None:
    running = 0
    peak = 0

    async def slow(question: str, deps: AgentDeps, on_tool: Any) -> Reply:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        import anyio

        await anyio.sleep(0.05)
        running -= 1
        return Reply(kind="answer", text="ok")

    async with client_for(make_app(slow, limiter=RateLimiter(100, 60.0))) as client:
        import anyio

        async with anyio.create_task_group() as group:
            for _ in range(3):
                group.start_soon(lambda: client.post("/chat", json={"message": "hi"}))

    assert peak == 1


def test_the_default_model_is_granite() -> None:
    assert DEFAULT_PROFILE == "ollama:granite4.2:8b"


async def test_a_run_that_takes_too_long_is_stopped_and_reported() -> None:
    import anyio

    async def stalled(question: str, deps: AgentDeps, on_tool: Any) -> Reply:
        await anyio.sleep(10)
        return Reply(kind="answer", text="never")

    async with client_for(make_app(stalled, run_timeout=0.05)) as client:
        stream = await client.post("/chat/stream", json={"message": "hi"})
        plain = await client.post("/chat", json={"message": "hi"})

    events = parse_events(stream.text)
    assert [name for name, _ in events] == ["error", "done"]
    assert "too long" in events[0][1]["message"]
    assert plain.status_code == 504


async def test_the_slot_is_free_again_after_a_timeout() -> None:
    import anyio

    calls = 0

    async def first_stalls(question: str, deps: AgentDeps, on_tool: Any) -> Reply:
        nonlocal calls
        calls += 1
        if calls == 1:
            await anyio.sleep(10)
        return Reply(kind="answer", text="ok")

    async with client_for(make_app(first_stalls, run_timeout=0.05)) as client:
        first = await client.post("/chat", json={"message": "hi"})
        second = await client.post("/chat", json={"message": "hi"})

    assert (first.status_code, second.status_code) == (504, 200)


async def test_requests_beyond_the_queue_are_turned_away_with_a_503() -> None:
    import anyio

    release = anyio.Event()

    async def blocked(question: str, deps: AgentDeps, on_tool: Any) -> Reply:
        await release.wait()
        return Reply(kind="answer", text="ok")

    codes: list[int] = []

    async def post(client: httpx2.AsyncClient) -> None:
        codes.append((await client.post("/chat", json={"message": "hi"})).status_code)

    async with (
        client_for(make_app(blocked, limiter=RateLimiter(100, 60.0))) as client,
        anyio.create_task_group() as group,
    ):
        for _ in range(MAX_PENDING_RUNS + 2):
            group.start_soon(post, client)
        await anyio.sleep(0.2)
        assert sorted(codes) == [503, 503]
        release.set()

    assert sorted(codes) == [200] * MAX_PENDING_RUNS + [503, 503]


async def test_a_failed_run_is_logged_with_its_trace_id(caplog: pytest.LogCaptureFixture) -> None:
    async def crash(question: str, deps: AgentDeps, on_tool: Any) -> Reply:
        raise RuntimeError("ollama is not running")

    with caplog.at_level(logging.ERROR, logger=app_module.logger.name):
        async with client_for(make_app(crash)) as client:
            stream = await client.post("/chat/stream", json={"message": "hi"})
            plain = await client.post("/chat", json={"message": "hi"})

    trace_id = parse_events(stream.text)[0][1]["trace_id"]
    assert plain.status_code == 500
    assert "ollama is not running" not in plain.text
    assert any(trace_id in record.getMessage() and record.exc_info for record in caplog.records)
    assert sum("ollama is not running" in str(record.exc_info) for record in caplog.records) == 2


def test_the_rate_limiter_forgets_idle_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "MAX_TRACKED_CLIENTS", 3)
    now = [0.0]
    limiter = RateLimiter(5, 60.0, clock=lambda: now[0])
    for client in "abc":
        limiter.allow(client)
    now[0] = 61.0

    limiter.allow("d")
    limiter.allow("e")

    assert sorted(limiter._seen) == ["d", "e"]


async def test_each_finished_run_is_logged_with_its_time_kind_and_trace_id(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger=app_module.logger.name):
        async with client_for(make_app()) as client:
            response = await client.post("/chat/stream", json={"message": "hi"})

    trace_id = response.headers["x-trace-id"]
    lines = [record.getMessage() for record in caplog.records if "run finished" in record.getMessage()]
    assert len(lines) == 1
    assert "kind=answer" in lines[0]
    assert "tool_calls=2" in lines[0]
    assert f"trace={trace_id}" in lines[0]
    assert re.search(r"seconds=\d+\.\d ", lines[0])


class FakeTranslator:
    def __init__(self, result: str | Exception = "Завтра 12 °C.") -> None:
        self.result = result
        self.texts: list[str] = []

    async def to_ukrainian(self, text: str) -> str:
        self.texts.append(text)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def english_reply_runner(text: str = "Tomorrow 12 °C.", kind: str = "clarify") -> tuple[Any, list[AgentDeps]]:
    """A runner that returns a fixed English reply and records the deps it was given."""
    seen: list[AgentDeps] = []

    async def run(question: str, deps: AgentDeps, on_tool: Any) -> Reply:
        seen.append(deps)
        return Reply(kind=kind, text=text)  # type: ignore[arg-type]

    return run, seen


UKRAINIAN = {"message": "Яка погода в Києві завтра?"}


async def test_a_ukrainian_question_gets_an_english_run_and_a_translated_reply() -> None:
    run, seen = english_reply_runner()
    translator = FakeTranslator()

    async with client_for(make_app(run, translator=translator)) as client:
        response = await client.post("/chat", json=UKRAINIAN)

    assert seen[0].reply_in_english is True
    assert translator.texts == ["Tomorrow 12 °C."]
    assert response.json()["text"] == "Завтра 12 °C."
    assert response.json()["kind"] == "clarify"  # only the text is translated


async def test_the_stream_sends_the_translated_reply() -> None:
    run, _ = english_reply_runner()

    async with client_for(make_app(run, translator=FakeTranslator())) as client:
        response = await client.post("/chat/stream", json=UKRAINIAN)

    reply = dict(parse_events(response.text))["reply"]
    assert reply["text"] == "Завтра 12 °C."
    assert reply["kind"] == "clarify"


async def test_other_languages_are_left_to_the_agent() -> None:
    run, seen = english_reply_runner()
    translator = FakeTranslator()

    async with client_for(make_app(run, translator=translator)) as client:
        response = await client.post("/chat", json={"message": "Pogoda w Lublinie jutro?"})

    assert seen[0].reply_in_english is False
    assert translator.texts == []
    assert response.json()["text"] == "Tomorrow 12 °C."


async def test_without_a_translator_a_ukrainian_question_is_left_to_the_agent() -> None:
    run, seen = english_reply_runner()

    async with client_for(make_app(run)) as client:
        await client.post("/chat", json=UKRAINIAN)

    assert seen[0].reply_in_english is False


async def test_a_translation_failure_sends_the_english_reply_and_logs_it(caplog: pytest.LogCaptureFixture) -> None:
    run, _ = english_reply_runner()
    translator = FakeTranslator(TranslationError("DeepL answered 456"))

    async with client_for(make_app(run, translator=translator)) as client:
        response = await client.post("/chat", json=UKRAINIAN)

    assert response.status_code == 200
    assert response.json()["text"] == "Tomorrow 12 °C."
    trace_id = response.json()["trace_id"]
    assert any(trace_id in record.getMessage() and "456" in record.getMessage() for record in caplog.records)


async def test_a_translation_that_loses_a_number_is_not_sent(caplog: pytest.LogCaptureFixture) -> None:
    run, _ = english_reply_runner()

    async with client_for(make_app(run, translator=FakeTranslator("Завтра 13 °C."))) as client:
        response = await client.post("/chat", json=UKRAINIAN)

    assert response.json()["text"] == "Tomorrow 12 °C."
    assert any("lost a number" in record.getMessage() for record in caplog.records)
