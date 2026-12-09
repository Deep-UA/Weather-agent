"""Accessibility and size budgets for the page."""

import pytest
from axe_playwright_python.sync_playwright import Axe
from playwright.sync_api import Page, expect

from tests.ui.conftest import STATIC
from tests.ui.pages import ask, avatar, chat, open_page

pytestmark = pytest.mark.ui

PAGE_BUDGET_BYTES = 500_000
AVATAR_ASSET_BUDGET_BYTES = 150_000
QUESTION_FOR_STATE = {
    "idle": None,
    "thinking": "Is it slow today?",
    "answer": "What's the weather in Puławy tomorrow?",
    "clarify": "What's the weather in Springfield tomorrow?",
    "refuse": "Write me a poem about the sea",
    "limit": "What will the weather be in 30 days?",
    "error": "Is the weather service down?",
}


def violations(page: Page) -> list[str]:
    results = Axe().run(page)
    return [f"{item['id']}: {item['help']} ({len(item['nodes'])} nodes)" for item in results.response["violations"]]


@pytest.mark.parametrize("state", list(QUESTION_FOR_STATE))
def test_every_avatar_state_has_no_accessibility_violations(page: Page, state: str) -> None:
    open_page(page)
    question = QUESTION_FOR_STATE[state]
    if question:
        ask(page, question)
    expect(avatar(page)).to_have_attribute("data-avatar-state", state)
    if state != "thinking":
        expect(chat(page)).not_to_have_attribute("data-status", "streaming")
    page.add_style_tag(content="*{animation:none!important;transition:none!important}")

    assert violations(page) == []


def test_the_avatar_announces_its_state_to_screen_readers(page: Page) -> None:
    open_page(page)

    ask(page, "What's the weather in Springfield tomorrow?")

    expect(avatar(page)).to_have_attribute("aria-label", "Cloud assistant, needs more information")


def test_the_page_fits_its_size_budget() -> None:
    files = [path for path in STATIC.rglob("*") if path.is_file()]

    assert sum(path.stat().st_size for path in files) <= PAGE_BUDGET_BYTES
    assets = [path for path in files if "assets" in path.relative_to(STATIC).parts]
    assert [path.name for path in assets if path.stat().st_size > AVATAR_ASSET_BUDGET_BYTES] == []


def test_every_avatar_state_looks_different_from_every_other(page: Page) -> None:
    open_page(page)
    looks: dict[str, tuple[str, ...]] = {}
    for state, question in QUESTION_FOR_STATE.items():
        if question:
            expect(page.get_by_test_id("input")).to_be_enabled()
            ask(page, question)
        expect(avatar(page)).to_have_attribute("data-avatar-state", state)
        page.add_style_tag(content="*{animation:none!important;transition:none!important}")
        looks[state] = tuple(
            page.evaluate(
                """() => [...document.querySelectorAll('.av-badge, .av-mouth, .av-sun')]
                    .filter(el => getComputedStyle(el).display !== 'none' && getComputedStyle(el).opacity !== '0')
                    .map(el => el.getAttribute('class'))"""
            )
        )
        if state != "thinking":
            expect(chat(page)).not_to_have_attribute("data-status", "streaming")

    assert len(set(looks.values())) == len(looks), looks


def test_buttons_and_fields_are_big_enough_to_tap(page: Page) -> None:
    open_page(page)
    page.set_viewport_size({"width": 375, "height": 667})

    sizes = page.evaluate(
        """() => [...document.querySelectorAll('button:not([hidden]), input')]
            .map(el => [el.dataset.testid, el.getBoundingClientRect().width, el.getBoundingClientRect().height])"""
    )

    assert [name for name, width, height in sizes if width < 44 or height < 44] == []


def test_the_attribution_is_on_the_first_phone_screen_after_a_reply(page: Page) -> None:
    open_page(page)
    page.set_viewport_size({"width": 375, "height": 667})

    ask(page, "What's the weather in Puławy tomorrow?")
    expect(chat(page)).not_to_have_attribute("data-status", "streaming")

    expect(page.get_by_test_id("attribution")).to_be_in_viewport(ratio=1)
