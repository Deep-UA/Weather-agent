"""Language detection, the number check and the DeepL client (HTTP mocked, no key, no network)."""

import json

import httpx2
import pytest

from tests.support.mock_http import MockHTTP, json_reply
from weather_agent.agent import detect_language
from weather_api.translation import (
    DEEPL_FREE_URL,
    DEEPL_PRO_URL,
    DeepLTranslator,
    TranslationError,
    numbers_preserved,
)

pytestmark = [pytest.mark.unit, pytest.mark.anyio]

KEY = "test-key:fx"


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Яка погода в Києві завтра?", True),
        ("Погода в Львові", True),
        ("Чи буде дощ в Варшаві?", True),
        ("Какая погода в Москве?", False),
        ("Это погода в Київ?", False),  # Russian and Ukrainian letters mixed: not clearly Ukrainian
        ("What's the weather in Київ tomorrow?", True),
        ("What's the weather in Warsaw?", False),
        ("Pogoda w Lublinie", False),
        ("Варшава", False),
    ],
)
def test_only_clearly_ukrainian_questions_are_translated(question: str, expected: bool) -> None:
    assert (detect_language(question) == "uk") is expected


@pytest.mark.parametrize(
    ("source", "translated", "expected"),
    [
        ("12 °C at most, 60% rain.", "максимум 12 °C, дощ — 60 %.", True),
        ("rained 2.3 mm", "опади 2,3 мм", True),
        ("about 25,000 people", "приблизно 25 000 людей", True),
        ("0 °C and snow", "0 °C, сніг", True),
        ("On 2025-03-14 it was 11 °C.", "14 березня 2025 року було 11 °C.", True),
        ("12 °C at most", "максимум 13 °C", False),
        ("between 2 °C and 9 °C", "від 2 °C", False),
        ("no numbers here", "тут немає чисел", True),
    ],
)
def test_the_number_check_accepts_reformatting_and_catches_changes(
    source: str, translated: str, expected: bool
) -> None:
    assert numbers_preserved(source, translated) is expected


def reply_with(text: str) -> httpx2.Response:
    return json_reply(200, body={"translations": [{"detected_source_language": "EN", "text": text}]})


async def test_the_text_is_sent_to_deepl_with_the_key_and_the_translation_comes_back(mock_http: MockHTTP) -> None:
    route = mock_http.post(DEEPL_FREE_URL, reply_with("Завтра 12 °C."))

    async with mock_http.client() as client:
        text = await DeepLTranslator(client, KEY).to_ukrainian("Tomorrow 12 °C.")

    assert text == "Завтра 12 °C."
    request = route.calls[0]
    assert request.headers["authorization"] == f"DeepL-Auth-Key {KEY}"
    assert json.loads(request.content) == {"text": ["Tomorrow 12 °C."], "source_lang": "EN", "target_lang": "UK"}


async def test_a_key_without_the_free_suffix_uses_the_pro_host(mock_http: MockHTTP) -> None:
    mock_http.post(DEEPL_PRO_URL, reply_with("Так."))

    async with mock_http.client() as client:
        assert await DeepLTranslator(client, "pro-key").to_ukrainian("Yes.") == "Так."


@pytest.mark.parametrize("status", [403, 429, 456, 500])
async def test_a_failed_call_raises_and_is_never_retried(mock_http: MockHTTP, status: int) -> None:
    route = mock_http.post(DEEPL_FREE_URL, json_reply(status, body={"message": "no"}))

    async with mock_http.client() as client:
        with pytest.raises(TranslationError, match=str(status)):
            await DeepLTranslator(client, KEY).to_ukrainian("Hello.")

    assert len(route.calls) == 1


async def test_a_network_error_or_an_odd_response_raises_translation_error(mock_http: MockHTTP) -> None:
    mock_http.post(DEEPL_FREE_URL, httpx2.ReadTimeout, json_reply(200, body={"translations": []}))

    async with mock_http.client() as client:
        translator = DeepLTranslator(client, KEY)
        with pytest.raises(TranslationError, match="ReadTimeout"):
            await translator.to_ukrainian("Hello.")
        with pytest.raises(TranslationError, match="unexpected"):
            await translator.to_ukrainian("Hello.")


async def test_the_key_never_appears_in_an_error(mock_http: MockHTTP) -> None:
    mock_http.post(DEEPL_FREE_URL, json_reply(403, body={}))

    async with mock_http.client() as client:
        with pytest.raises(TranslationError) as raised:
            await DeepLTranslator(client, KEY).to_ukrainian("Hello.")

    assert KEY not in str(raised.value)
