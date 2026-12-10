"""The chat page against the real service: each avatar state must come from a real `/chat/stream`, not a recording.

The agent is scripted (no model, no network); everything between the page and the agent is the real code:
FastAPI, the SSE framing, the rate limiter, the page's own static files.
"""

import pytest
from playwright.sync_api import Browser, Page, expect

from tests.ui.conftest import LiveService
from tests.ui.pages import ask, avatar, chat

pytestmark = pytest.mark.ui

SCENARIOS = [
    ("What's the weather in Puławy tomorrow?", "answer", "done"),
    ("What's the weather in Springfield tomorrow?", "clarify", "done"),
    ("Write me a poem about the sea", "refuse", "done"),
    ("What will the weather be in 30 days?", "limit", "done"),
    ("Is the weather service down?", "error", "done"),  # the agent reports a failure: kind "error"
    ("Please crash", "error", "error"),  # the run itself fails: an `error` event
]


@pytest.mark.parametrize(("question", "state", "status"), SCENARIOS, ids=[scenario[1] for scenario in SCENARIOS])
def test_each_avatar_state_shows_from_the_real_stream(
    page: Page, live_service: LiveService, question: str, state: str, status: str
) -> None:
    page.goto(f"{live_service.url}/")  # no `source`: the page's default is the live service

    ask(page, question)

    expect(chat(page)).to_have_attribute("data-status", status)
    expect(avatar(page)).to_have_attribute("data-avatar-state", state)
    expect(page.get_by_test_id("message-agent")).to_have_count(1)


def test_the_avatar_thinks_while_the_real_run_is_going(page: Page, live_service: LiveService) -> None:
    page.goto(f"{live_service.url}/")

    ask(page, "Is it slow today?")

    expect(chat(page)).to_have_attribute("data-status", "streaming")
    expect(avatar(page)).to_have_attribute("data-avatar-state", "thinking")


def test_stop_makes_the_service_drop_the_run(page: Page, live_service: LiveService) -> None:
    page.goto(f"{live_service.url}/")
    ask(page, "Is it slow today?")
    expect(chat(page)).to_have_attribute("data-status", "streaming")

    page.get_by_test_id("stop").click()

    expect(chat(page)).to_have_attribute("data-status", "stopped")
    expect(avatar(page)).to_have_attribute("data-avatar-state", "idle")
    assert live_service.cancelled.wait(5), "the service kept running the agent after the page disconnected"


def test_a_follow_up_question_works_after_an_error(page: Page, live_service: LiveService) -> None:
    page.goto(f"{live_service.url}/")
    ask(page, "Please crash")
    expect(avatar(page)).to_have_attribute("data-avatar-state", "error")

    ask(page, "What's the weather in Puławy tomorrow?")

    expect(avatar(page)).to_have_attribute("data-avatar-state", "answer")
    expect(page.get_by_test_id("message-agent")).to_have_count(2)


def test_a_ukrainian_place_and_a_quick_button_give_a_reply_to_translate(page: Page, live_service: LiveService) -> None:
    page.goto(f"{live_service.url}/")
    page.get_by_test_id("place").fill("Вінниця")

    page.get_by_test_id("quick-now").click()

    expect(chat(page)).to_have_attribute("data-status", "done")
    question, deps = live_service.runs[0]
    assert question == "What's the weather now in Вінниця?"
    assert deps.language == "uk"


def test_a_typed_question_takes_the_place_field_with_it(page: Page, live_service: LiveService) -> None:
    page.goto(f"{live_service.url}/")
    page.get_by_test_id("place").fill("Вінниця")

    ask(page, "Will it rain tomorrow?")

    expect(chat(page)).to_have_attribute("data-status", "done")
    question, deps = live_service.runs[0]
    assert question == "Will it rain tomorrow? (place: Вінниця)"
    assert deps.language == "uk"


def test_an_unmarked_cyrillic_place_follows_the_browsers_ukrainian_locale(
    browser: Browser, live_service: LiveService
) -> None:
    context = browser.new_context(locale="uk-UA", timezone_id="Europe/Kyiv")
    page = context.new_page()
    page.set_default_timeout(5_000)
    page.goto(f"{live_service.url}/")
    page.get_by_test_id("place").fill("Одеса")

    page.get_by_test_id("quick-tomorrow").click()

    expect(chat(page)).to_have_attribute("data-status", "done")
    assert live_service.runs[0][1].language == "uk"
    context.close()


def test_a_latin_place_stays_english_even_in_a_ukrainian_browser(browser: Browser, live_service: LiveService) -> None:
    context = browser.new_context(locale="uk-UA", timezone_id="Europe/Kyiv")
    page = context.new_page()
    page.set_default_timeout(5_000)
    page.goto(f"{live_service.url}/")
    page.get_by_test_id("place").fill("Vinnytsia")

    page.get_by_test_id("quick-now").click()

    expect(chat(page)).to_have_attribute("data-status", "done")
    assert live_service.runs[0][1].language is None
    context.close()
