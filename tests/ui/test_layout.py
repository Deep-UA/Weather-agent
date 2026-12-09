"""The page works on a phone and on a desktop: nothing spills sideways and every control stays reachable."""

from collections.abc import Iterator

import pytest
from playwright.sync_api import Browser, Page, ViewportSize, expect

from tests.ui.pages import ask, open_page

pytestmark = pytest.mark.ui

VIEWPORTS: dict[str, ViewportSize] = {
    "phone": {"width": 375, "height": 667},
    "desktop": {"width": 1280, "height": 800},
}
CONTROLS = ["quick-now", "quick-tomorrow", "quick-weekend", "quick-week", "place", "input", "send", "new-chat"]


@pytest.fixture(params=list(VIEWPORTS))
def sized_page(request: pytest.FixtureRequest, browser: Browser, static_url: str) -> Iterator[Page]:
    context = browser.new_context(viewport=VIEWPORTS[request.param], timezone_id="Europe/Warsaw", locale="en-US")
    page = context.new_page()
    page.set_default_timeout(5_000)
    page.base_url = static_url  # type: ignore[attr-defined]
    yield page
    context.close()


def test_the_page_never_scrolls_sideways(sized_page: Page) -> None:
    open_page(sized_page)
    ask(sized_page, "What's the weather in Puławy tomorrow?")
    expect(sized_page.get_by_test_id("messages").locator("li").last).to_be_visible()

    widths = sized_page.evaluate("[document.documentElement.scrollWidth, document.documentElement.clientWidth]")

    assert widths[0] <= widths[1]


def test_every_control_and_the_attribution_fit_inside_the_viewport_width(sized_page: Page) -> None:
    open_page(sized_page)
    width = sized_page.viewport_size["width"]  # type: ignore[index]

    boxes = {}
    for test_id in [*CONTROLS, "attribution"]:
        box = sized_page.get_by_test_id(test_id).bounding_box()
        assert box is not None, test_id
        boxes[test_id] = box

    assert [name for name, box in boxes.items() if box["x"] < 0 or box["x"] + box["width"] > width] == []
