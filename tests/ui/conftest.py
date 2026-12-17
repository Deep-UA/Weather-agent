"""Fixtures for the browser tests: the static page on a throwaway local server and a Chromium per test."""

import asyncio
import functools
import http.server
import socket
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from playwright.sync_api import Browser, Page, sync_playwright

from tests.support.fakes import FakeWeatherProvider
from weather_agent.agent import AgentDeps, Reply
from weather_api.app import RateLimiter, create_app

STATIC = Path(__file__).resolve().parents[2] / "src" / "weather_api" / "static"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture(scope="session")
def static_url() -> Iterator[str]:
    handler = functools.partial(QuietHandler, directory=str(STATIC))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def browser() -> Iterator[Browser]:
    # Per test on purpose: sync Playwright keeps an event loop running while it is open, which would
    # break the anyio tests that run between the UI tests.
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch()
        yield chromium
        chromium.close()


@pytest.fixture
def page(browser: Browser, static_url: str) -> Iterator[Page]:
    # A fixed timezone and locale, so what the page sends doesn't depend on the machine running the test.
    context = browser.new_context(timezone_id="Europe/Warsaw", locale="en-US")
    page = context.new_page()
    page.set_default_timeout(5_000)
    page.base_url = static_url  # type: ignore[attr-defined]
    yield page
    context.close()


@dataclass
class LiveService:
    """The real FastAPI service (its stream, its static files) with a scripted agent, on a local port."""

    url: str
    cancelled: threading.Event = field(default_factory=threading.Event)
    runs: list[tuple[str, AgentDeps]] = field(default_factory=list)  # what the agent was asked, and with which deps


async def scripted_agent(question: str, deps: AgentDeps, on_tool: Any, cancelled: threading.Event) -> Reply:
    """Stands in for the model: the question's words pick the reply `kind`, like `fake-stream.js` does."""
    on_tool("geo_search_location")
    if "crash" in question:
        raise RuntimeError("the model is gone")
    if "slow" in question:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()  # the service dropped the run when the page disconnected
            raise
    if "springfield" in question.lower():
        return Reply(kind="clarify", text="Several places match: Springfield in Missouri or Illinois. Which one?")
    if "poem" in question:
        return Reply(kind="refuse", text="I only answer questions about the weather.")
    if "30 days" in question:
        return Reply(kind="limit", text="Forecasts cover up to 16 days ahead.")
    on_tool("weather_get_forecast")
    if "down" in question:
        return Reply(kind="error", text="Weather data is unavailable right now.")
    return Reply(kind="answer", text="Tomorrow in Puławy: light drizzle, -3.0 °C to 2.1 °C.")


@pytest.fixture
def live_service() -> Iterator[LiveService]:
    service = LiveService(url="")

    async def run(question: str, deps: AgentDeps, on_tool: Any, history: Any = ()) -> Reply:
        service.runs.append((question, deps))
        return await scripted_agent(question, deps, on_tool, service.cancelled)

    app = create_app(
        run=run,
        provider=FakeWeatherProvider(),
        clock=lambda: datetime(2026, 11, 1, 12, 0, tzinfo=UTC),
        limiter=RateLimiter(1_000, 60.0),
    )
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    thread = threading.Thread(target=lambda: server.run(sockets=[sock]), daemon=True)
    thread.start()
    while not server.started:
        thread.join(0.01)
    service.url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    yield service
    server.should_exit = True
    thread.join(5)
    sock.close()
