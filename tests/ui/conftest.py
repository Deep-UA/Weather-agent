"""Fixtures for the browser tests: the static page on a throwaway local server and a Chromium per test."""

import functools
import http.server
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, sync_playwright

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
