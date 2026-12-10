"""The chat page in a real browser, on the fake stream. Each reply kind must show as its avatar state."""

import json
from typing import Any

import pytest
from playwright.sync_api import Page, Route, expect

from tests.ui.pages import ask, avatar, chat, open_page

pytestmark = pytest.mark.ui

# What the fake stream sends back for each question, and the avatar state and chat status that must follow.
SCENARIOS = [
    ("What's the weather in Puławy tomorrow?", "answer", "done"),
    ("What's the weather in Springfield tomorrow?", "clarify", "done"),
    ("Write me a poem about the sea", "refuse", "done"),
    ("What will the weather be in 30 days?", "limit", "done"),
    ("Is the weather service down?", "error", "done"),  # the agent reports a failure: kind "error"
    ("Please crash", "error", "error"),  # the stream itself fails
]


def test_the_page_starts_idle_with_attribution(page: Page) -> None:
    open_page(page)

    expect(avatar(page)).to_have_attribute("data-avatar-state", "idle")
    expect(chat(page)).to_have_attribute("data-status", "idle")
    expect(page.get_by_test_id("attribution")).to_contain_text("Weather data by Open-Meteo.com")
    expect(page.get_by_test_id("attribution")).to_contain_text("Location data based on GeoNames")
    expect(page.get_by_test_id("stop")).to_be_hidden()


@pytest.mark.parametrize(("question", "state", "status"), SCENARIOS, ids=[scenario[1] for scenario in SCENARIOS])
def test_each_reply_kind_shows_as_an_avatar_state(page: Page, question: str, state: str, status: str) -> None:
    open_page(page)

    ask(page, question)

    expect(chat(page)).to_have_attribute("data-status", status)
    expect(avatar(page)).to_have_attribute("data-avatar-state", state)
    expect(page.get_by_test_id("message-agent")).to_have_attribute("data-kind", state)


def test_the_avatar_thinks_while_the_answer_streams(page: Page) -> None:
    open_page(page)

    ask(page, "Is it slow today?")

    expect(avatar(page)).to_have_attribute("data-avatar-state", "thinking")
    expect(chat(page)).to_have_attribute("data-status", "streaming")
    expect(page.get_by_test_id("status")).to_have_text("Looking up the place…")
    expect(page.get_by_test_id("stop")).to_be_visible()
    expect(page.get_by_test_id("send")).to_be_hidden()
    expect(page.get_by_test_id("input")).to_be_disabled()
    expect(chat(page)).to_have_attribute("data-status", "done", timeout=15_000)
    expect(avatar(page)).to_have_attribute("data-avatar-state", "answer")
    expect(page.get_by_test_id("stop")).to_be_hidden()


@pytest.mark.parametrize(
    ("chip", "place", "expected"),
    [
        ("now", "", "What's the weather now?"),
        ("tomorrow", "Puławy", "What's the weather tomorrow in Puławy?"),
        ("weekend", "Kraków", "What's the weather this weekend in Kraków?"),
        ("week", "Tokyo", "Give me the forecast for the next 7 days in Tokyo?"),
    ],
)
def test_quick_buttons_ask_a_question_for_the_place(page: Page, chip: str, place: str, expected: str) -> None:
    open_page(page)
    page.get_by_test_id("place").fill(place)

    page.get_by_test_id(f"quick-{chip}").click()

    expect(page.get_by_test_id("message-user").locator("p")).to_have_text(expected)
    expect(chat(page)).to_have_attribute("data-status", "done")


def test_stop_cancels_the_stream_and_leaves_no_answer(page: Page) -> None:
    open_page(page)
    ask(page, "Is it slow today?")
    expect(chat(page)).to_have_attribute("data-status", "streaming")

    page.get_by_test_id("stop").click()

    expect(chat(page)).to_have_attribute("data-status", "stopped")
    expect(avatar(page)).to_have_attribute("data-avatar-state", "idle")
    expect(page.get_by_test_id("message-agent")).to_have_count(0)
    expect(page.get_by_test_id("input")).to_be_enabled()
    expect(page.get_by_test_id("send")).to_be_visible()
    page.wait_for_timeout(1_500)  # the cancelled stream must not deliver a late answer
    expect(page.get_by_test_id("message-agent")).to_have_count(0)


def test_new_chat_clears_the_conversation(page: Page) -> None:
    open_page(page)
    ask(page, "What's the weather in Puławy tomorrow?")
    expect(chat(page)).to_have_attribute("data-status", "done")

    page.get_by_test_id("new-chat").click()

    expect(page.get_by_test_id("message-user")).to_have_count(0)
    expect(page.get_by_test_id("message-agent")).to_have_count(0)
    expect(avatar(page)).to_have_attribute("data-avatar-state", "idle")
    expect(chat(page)).to_have_attribute("data-status", "idle")


def test_new_chat_in_the_middle_of_a_stream_leaves_a_clean_page(page: Page) -> None:
    open_page(page)
    ask(page, "Is it slow today?")
    expect(chat(page)).to_have_attribute("data-status", "streaming")

    page.get_by_test_id("new-chat").click()
    page.wait_for_timeout(1_500)  # long enough for the cancelled stream to misbehave

    expect(page.get_by_test_id("message-user")).to_have_count(0)
    expect(chat(page)).to_have_attribute("data-status", "idle")
    expect(page.get_by_test_id("status")).to_have_text("Ask me about the weather.")


def test_an_answer_is_shown_as_text_and_never_as_html(page: Page) -> None:
    open_page(page)

    ask(page, "Show me xss")

    expect(chat(page)).to_have_attribute("data-status", "done")
    answer = page.get_by_test_id("message-agent").locator("p")
    expect(answer).to_have_text('<img src=x onerror="window.__xss = 1"> <b>not bold</b>')
    assert page.evaluate("window.__xss") is None
    expect(page.get_by_test_id("messages").locator("img, b")).to_have_count(0)


def test_reduced_motion_turns_the_avatar_animation_off(browser: Any, static_url: str) -> None:
    context = browser.new_context(reduced_motion="reduce")
    page = context.new_page()
    page.base_url = static_url
    open_page(page)

    assert page.locator(".av-body").evaluate("el => getComputedStyle(el).animationName") == "none"
    context.close()


def sse(*events: tuple[str, dict[str, Any]]) -> str:
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)


def test_the_live_source_posts_the_question_timezone_and_history(page: Page) -> None:
    requests: list[dict[str, Any]] = []

    def serve(route: Route) -> None:
        requests.append(json.loads(route.request.post_data or "{}"))
        reply = {"kind": "answer", "text": f"Reply {len(requests)}.", "trace_id": "t"}
        route.fulfill(
            status=200,
            headers={"content-type": "text/event-stream"},
            body=sse(("reply", reply), ("done", {})),
        )

    page.route("**/chat/stream", serve)
    open_page(page, source="live")

    ask(page, "First question")
    expect(chat(page)).to_have_attribute("data-status", "done")
    ask(page, "Second question")
    expect(page.get_by_test_id("message-agent")).to_have_count(2)

    assert requests[0] == {
        "message": "First question",
        "timezone": "Europe/Warsaw",
        "locale": "en-US",
        "history": [],
    }
    assert requests[1]["history"] == [
        {"role": "user", "text": "First question"},
        {"role": "assistant", "text": "Reply 1."},
    ]


def test_a_failing_service_shows_the_error_state(page: Page) -> None:
    page.route("**/chat/stream", lambda route: route.fulfill(status=500, body="boom"))
    open_page(page, source="live")

    ask(page, "What's the weather?")

    expect(chat(page)).to_have_attribute("data-status", "error")
    expect(avatar(page)).to_have_attribute("data-avatar-state", "error")
    expect(page.get_by_test_id("message-agent")).to_contain_text("The service answered 500.")


def test_a_stream_that_ends_without_an_answer_shows_the_error_state(page: Page) -> None:
    page.route(
        "**/chat/stream",
        lambda route: route.fulfill(status=200, headers={"content-type": "text/event-stream"}, body=sse(("done", {}))),
    )
    open_page(page, source="live")

    ask(page, "What's the weather?")

    expect(avatar(page)).to_have_attribute("data-avatar-state", "error")
    expect(page.get_by_test_id("message-agent")).to_contain_text("cut off")


def test_the_page_defaults_to_the_live_service_not_the_fake_stream(page: Page) -> None:
    seen: list[str] = []

    def serve(route: Route) -> None:
        seen.append(route.request.url)
        reply = {"kind": "answer", "text": "From the service.", "trace_id": "t"}
        route.fulfill(
            status=200, headers={"content-type": "text/event-stream"}, body=sse(("reply", reply), ("done", {}))
        )

    page.route("**/chat/stream", serve)
    page.goto(f"{page.base_url}/index.html")  # type: ignore[attr-defined]

    ask(page, "What's the weather in Paris?")

    expect(page.get_by_test_id("message-agent")).to_contain_text("From the service.")
    assert len(seen) == 1


def test_a_long_reply_is_cut_to_the_services_limit_before_it_goes_back_as_history(page: Page) -> None:
    requests: list[dict[str, Any]] = []

    def serve(route: Route) -> None:
        requests.append(json.loads(route.request.post_data or "{}"))
        reply = {"kind": "answer", "text": "x" * 2500, "trace_id": "t"}
        route.fulfill(
            status=200, headers={"content-type": "text/event-stream"}, body=sse(("reply", reply), ("done", {}))
        )

    page.route("**/chat/stream", serve)
    open_page(page, source="live")

    ask(page, "First")
    expect(chat(page)).to_have_attribute("data-status", "done")
    ask(page, "Second")
    expect(page.get_by_test_id("message-agent")).to_have_count(2)

    assert [len(turn["text"]) for turn in requests[1]["history"]] == [5, 2000]
