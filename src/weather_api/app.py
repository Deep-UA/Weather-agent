"""The chat service: `/health`, `/chat` and `/chat/stream` in front of the weather agent.

`/chat/stream` sends server-sent events in the contract the page already uses (see `static/fake-stream.js`):

    event: tool   data: {"name": "geo_search_location"}                 a tool call started
    event: reply  data: {"kind": ..., "text": ..., "trace_id": ...}     the agent's answer
    event: error  data: {"message": ..., "trace_id": ...}               the run itself failed
    event: done   data: {}                                              always last

Every request gets a trace ID, also sent as the `x-trace-id` header. The model comes from `WEATHER_MODEL`.
Open-Meteo and GeoNames attribution is part of every `/chat` response and of the page.
"""

import asyncio
import json
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

import httpx2
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from weather_agent.agent import AgentDeps, Reply, ask, build_agent, detect_language
from weather_agent.model import build_model, get_profile
from weather_api.translation import (
    DeepLTranslator,
    TranslationError,
    Translator,
    numbers_preserved,
)
from weather_core.cache import CachedWeatherProvider
from weather_core.dates import resolve_timezone, utc_now
from weather_core.open_meteo import OpenMeteoProvider
from weather_core.provider import WeatherProvider

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)  # one line per finished run; uvicorn leaves application loggers unconfigured

STATIC = Path(__file__).parent / "static"
ATTRIBUTION = "Weather data by Open-Meteo.com. Location data based on GeoNames."
MAX_MESSAGE_CHARS = 500
MAX_HISTORY_TURNS = 10
MAX_HISTORY_CHARS = 2000
RATE_LIMIT = 10  # requests per client per window
RATE_WINDOW_SECONDS = 60.0
MAX_CONCURRENT_RUNS = 1  # a local model runs one question at a time
MAX_PENDING_RUNS = 4  # running plus waiting for the slot; more are turned away with a 503
RUN_TIMEOUT_SECONDS = 300.0  # per run, not counting the wait; the slowest local model needs about 160 s
MAX_TRACKED_CLIENTS = 1024  # past this, the limiter forgets clients whose window has passed


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=MAX_HISTORY_CHARS)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    timezone: str = Field(default="UTC", max_length=64)
    # Accepted and capped, not used yet: whether the agent sees earlier turns is still open (plan, Q4).
    history: list[Turn] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)


class ChatResponse(BaseModel):
    kind: str
    text: str
    trace_id: str
    attribution: str = ATTRIBUTION


class RateLimiter:
    """At most `limit` requests per client in a sliding window. In memory, so one process only.

    Clients are told apart by `request.client.host`. Behind a proxy that is the proxy's address, so run uvicorn
    with `--proxy-headers --forwarded-allow-ips=<proxy address>` to get the real client address instead.
    """

    def __init__(self, limit: int, window: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._limit, self._window, self._clock = limit, window, clock
        self._seen: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, client: str) -> bool:
        now = self._clock()
        if len(self._seen) > MAX_TRACKED_CLIENTS:
            self._forget_idle(now)
        hits = self._seen[client]
        while hits and now - hits[0] >= self._window:
            hits.popleft()
        if len(hits) >= self._limit:
            return False
        hits.append(now)
        return True

    def _forget_idle(self, now: float) -> None:
        idle = [client for client, hits in self._seen.items() if not hits or now - hits[-1] >= self._window]
        for client in idle:
            del self._seen[client]


def create_app(
    *,
    run: Callable[..., object] | None = None,
    run_timeout: float = RUN_TIMEOUT_SECONDS,
    provider: WeatherProvider | None = None,
    translator: Translator | None = None,
    clock: Callable[[], datetime] = utc_now,
    limiter: RateLimiter | None = None,
    serve_static: bool = True,
) -> FastAPI:
    """Build the service. Tests pass a scripted agent runner, a fake provider and a fixed clock.

    A question in Ukrainian is answered in English by the agent and translated by `translator`. Without one,
    `DEEPL_API_KEY` in the environment turns on DeepL (only for the real agent); with neither, the agent
    answers in the user's language itself.
    """
    limiter = limiter or RateLimiter(RATE_LIMIT, RATE_WINDOW_SECONDS)
    slots = asyncio.Semaphore(MAX_CONCURRENT_RUNS)
    pending = 0

    model_name = "scripted"

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        nonlocal model_name, translator
        logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.WARNING)
        client = httpx2.AsyncClient()
        app.state.provider = provider or CachedWeatherProvider(OpenMeteoProvider(client))
        if run is None:
            profile = get_profile()
            model_name = profile.name
            app.state.agent = build_agent(build_model(profile), profile)
            if translator is None and (key := os.environ.get("DEEPL_API_KEY")):
                translator = DeepLTranslator(client, key)
        try:
            yield
        finally:
            await client.aclose()

    app = FastAPI(title="Weather agent", lifespan=lifespan)

    def guard(request: Request) -> str:
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            raise HTTPException(429, "Too many requests. Please wait a minute.")
        return uuid.uuid4().hex

    TraceId = Annotated[str, Depends(guard)]

    async def run_agent(request: Request, body: ChatRequest, on_tool: Callable[[str], None], english: bool) -> Reply:
        deps = AgentDeps(
            provider=request.app.state.provider,
            now=clock(),
            timezone=resolve_timezone(body.timezone),
            reply_in_english=english,
        )
        if run is not None:
            reply: Reply = await run(body.message, deps, on_tool)  # type: ignore[misc]
            return reply
        result = await ask(request.app.state.agent, body.message, deps, on_tool=on_tool)
        return result.reply

    async def to_ukrainian(service: Translator, reply: Reply, trace_id: str) -> Reply:
        """The reply in Ukrainian, or the English one when the translation fails or loses a number."""
        try:
            text = await service.to_ukrainian(reply.text)
        except TranslationError as error:
            logger.warning("translation failed, sending English (trace %s): %s", trace_id, error)
            return reply
        if not numbers_preserved(reply.text, text):
            logger.warning("translation lost a number, sending English (trace %s)", trace_id)
            return reply
        return reply.model_copy(update={"text": text})

    def admit() -> None:
        if pending >= MAX_PENDING_RUNS:
            raise HTTPException(503, "The service is busy. Please try again in a minute.")

    async def execute(request: Request, body: ChatRequest, on_tool: Callable[[str], None], trace_id: str) -> Reply:
        """Wait for the model's slot, then run the agent with a time limit (the wait doesn't count)."""
        nonlocal pending
        pending += 1
        tool_calls = 0
        active = translator if detect_language(body.message) == "uk" else None

        def count_tool(name: str) -> None:
            nonlocal tool_calls
            tool_calls += 1
            on_tool(name)

        queued = time.perf_counter()
        try:
            async with slots, asyncio.timeout(run_timeout):
                started = time.perf_counter()
                reply = await run_agent(request, body, count_tool, active is not None)
                finished = time.perf_counter()
        finally:
            pending -= 1
        logger.info(
            "run finished kind=%s model=%s seconds=%.1f waited=%.1f tool_calls=%d trace=%s",
            reply.kind,
            model_name,
            finished - started,
            started - queued,
            tool_calls,
            trace_id,
        )
        return reply if active is None else await to_ukrainian(active, reply, trace_id)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/chat")
    async def chat(request: Request, body: ChatRequest, trace_id: TraceId) -> ChatResponse:
        admit()
        try:
            reply = await execute(request, body, lambda _name: None, trace_id)
        except TimeoutError:
            logger.warning("agent run timed out (trace %s)", trace_id)
            raise HTTPException(504, "The model took too long. Please try again.") from None
        except Exception:
            logger.exception("agent run failed (trace %s)", trace_id)
            raise HTTPException(500, "The agent failed. Please try again.") from None
        return ChatResponse(kind=reply.kind, text=reply.text, trace_id=trace_id)

    @app.post("/chat/stream")
    async def chat_stream(request: Request, body: ChatRequest, trace_id: TraceId) -> StreamingResponse:
        admit()

        def frame(event: str, data: dict[str, object]) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        async def events() -> AsyncIterator[str]:
            queue: asyncio.Queue[str | None] = asyncio.Queue()

            async def work() -> None:
                try:
                    reply = await execute(
                        request, body, lambda name: queue.put_nowait(frame("tool", {"name": name})), trace_id
                    )
                    queue.put_nowait(frame("reply", {"kind": reply.kind, "text": reply.text, "trace_id": trace_id}))
                except TimeoutError:
                    logger.warning("agent run timed out (trace %s)", trace_id)
                    message = "The model took too long. Please try again."
                    queue.put_nowait(frame("error", {"message": message, "trace_id": trace_id}))
                except Exception:
                    logger.exception("agent run failed (trace %s)", trace_id)
                    message = "The agent failed. Please try again."
                    queue.put_nowait(frame("error", {"message": message, "trace_id": trace_id}))
                finally:
                    queue.put_nowait(frame("done", {}))
                    queue.put_nowait(None)

            task = asyncio.create_task(work())
            try:
                while (item := await queue.get()) is not None:
                    yield item
            finally:
                task.cancel()  # the client left (Stop): don't keep a model busy for nobody

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"x-trace-id": trace_id, "cache-control": "no-cache"},
        )

    if serve_static:
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app
