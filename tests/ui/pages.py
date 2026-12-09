"""Small helpers shared by the browser tests."""

from playwright.sync_api import Locator, Page


def open_page(page: Page, **query: str) -> None:
    """Open the page on the fake stream (unless `source` says otherwise) with short gaps between events."""
    options = {"source": "fake", "gap": "10", **query}
    page.goto(f"{page.base_url}/index.html?" + "&".join(f"{key}={value}" for key, value in options.items()))  # type: ignore[attr-defined]


def ask(page: Page, question: str) -> None:
    page.get_by_test_id("input").fill(question)
    page.get_by_test_id("send").click()


def avatar(page: Page) -> Locator:
    return page.get_by_test_id("avatar")


def chat(page: Page) -> Locator:
    return page.get_by_test_id("chat")
