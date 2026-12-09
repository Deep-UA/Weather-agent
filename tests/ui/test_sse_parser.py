"""`sse.js` in the browser: the page parses the event stream itself, so the parser gets its own tests."""

from typing import Any

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.ui

PARSE = """
async (chunks) => {
  const { parseSSE } = await import("/sse.js");
  const body = new ReadableStream({
    start(controller) {
      for (const bytes of chunks) controller.enqueue(new Uint8Array(bytes));
      controller.close();
    },
  });
  const events = [];
  for await (const event of parseSSE(body)) events.push(event);
  return events;
}
"""


def parse(page: Page, *chunks: str | bytes) -> list[dict[str, Any]]:
    encoded = [list(chunk if isinstance(chunk, bytes) else chunk.encode()) for chunk in chunks]
    events: list[dict[str, Any]] = page.evaluate(PARSE, encoded)
    return events


@pytest.fixture
def loaded(page: Page) -> Page:
    page.goto(f"{page.base_url}/index.html")  # type: ignore[attr-defined]
    return page


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        pytest.param(
            ['event: reply\ndata: {"kind":"answer"}\n\n'],
            [{"type": "reply", "data": {"kind": "answer"}}],
            id="one-event",
        ),
        pytest.param(
            ['event: tool\ndata: {"a":1}\n\nevent: done\ndata: {}\n\n'],
            [{"type": "tool", "data": {"a": 1}}, {"type": "done", "data": {}}],
            id="two-events-in-one-chunk",
        ),
        pytest.param(
            ["event: rep", 'ly\ndata: {"kind"', ':"answer"}\n', "\n"],
            [{"type": "reply", "data": {"kind": "answer"}}],
            id="split-mid-line-and-mid-separator",
        ),
        pytest.param(
            ['event: tool\r\ndata: {"a":1}\r\n\r\n'], [{"type": "tool", "data": {"a": 1}}], id="crlf-line-endings"
        ),
        pytest.param(
            ["data: first\ndata: second\n\n"],
            [{"type": "message", "data": "first\nsecond"}],
            id="multi-line-data-and-default-type",
        ),
        pytest.param(
            [": a comment\nevent: tool\ndata: {}\n\n"], [{"type": "tool", "data": {}}], id="comments-are-ignored"
        ),
        pytest.param(
            ["event: tool\nid: 7\nretry: 100\ndata: {}\n\n"],
            [{"type": "tool", "data": {}}],
            id="other-fields-are-ignored",
        ),
        pytest.param(
            ["event: note\ndata: not json\n\n"], [{"type": "note", "data": "not json"}], id="non-json-data-stays-text"
        ),
        pytest.param(["event: ping\n\n"], [], id="an-event-without-data-is-dropped"),
        pytest.param(['event: reply\ndata: {"kind":"answer"}'], [], id="an-event-cut-off-at-the-end-is-dropped"),
        pytest.param([""], [], id="empty-stream"),
        pytest.param(
            [
                'event: reply\ndata: {"text":"Puławy"}\n\n'.encode()[:34],
                'event: reply\ndata: {"text":"Puławy"}\n\n'.encode()[34:],
            ],
            [{"type": "reply", "data": {"text": "Puławy"}}],
            id="a-multibyte-character-split-between-chunks",
        ),
    ],
)
def test_parse_sse(loaded: Page, chunks: list[str | bytes], expected: list[dict[str, Any]]) -> None:
    assert parse(loaded, *chunks) == expected
