"""Language detection, the number check and the DeepL client (HTTP mocked, no key, no network)."""

import json
import os
from pathlib import Path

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
    translator_from_env,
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
        ("On 2025-03-14 it was 11.5 °C.", "14 marca 2025 r. było 11,5 °C.", True),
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
        text = await DeepLTranslator(client, KEY).translate("Tomorrow 12 °C.", "uk")

    assert text == "Завтра 12 °C."
    request = route.calls[0]
    assert request.headers["authorization"] == f"DeepL-Auth-Key {KEY}"
    assert json.loads(request.content) == {"text": ["Tomorrow 12 °C."], "source_lang": "EN", "target_lang": "UK"}


async def test_polish_goes_to_deepl_as_pl(mock_http: MockHTTP) -> None:
    route = mock_http.post(DEEPL_FREE_URL, reply_with("Jutro 12 °C."))

    async with mock_http.client() as client:
        assert await DeepLTranslator(client, KEY).translate("Tomorrow 12 °C.", "pl") == "Jutro 12 °C."

    assert json.loads(route.calls[0].content)["target_lang"] == "PL"


async def test_a_key_without_the_free_suffix_uses_the_pro_host(mock_http: MockHTTP) -> None:
    mock_http.post(DEEPL_PRO_URL, reply_with("Так."))

    async with mock_http.client() as client:
        assert await DeepLTranslator(client, "pro-key").translate("Yes.", "uk") == "Так."


@pytest.mark.parametrize("status", [403, 429, 456, 500])
async def test_a_failed_call_raises_and_is_never_retried(mock_http: MockHTTP, status: int) -> None:
    route = mock_http.post(DEEPL_FREE_URL, json_reply(status, body={"message": "no"}))

    async with mock_http.client() as client:
        with pytest.raises(TranslationError, match=str(status)):
            await DeepLTranslator(client, KEY).translate("Hello.", "uk")

    assert len(route.calls) == 1


async def test_a_network_error_or_an_odd_response_raises_translation_error(mock_http: MockHTTP) -> None:
    mock_http.post(DEEPL_FREE_URL, httpx2.ReadTimeout, json_reply(200, body={"translations": []}))

    async with mock_http.client() as client:
        translator = DeepLTranslator(client, KEY)
        with pytest.raises(TranslationError, match="ReadTimeout"):
            await translator.translate("Hello.", "uk")
        with pytest.raises(TranslationError, match="unexpected"):
            await translator.translate("Hello.", "uk")


async def test_the_key_never_appears_in_an_error(mock_http: MockHTTP) -> None:
    mock_http.post(DEEPL_FREE_URL, json_reply(403, body={}))

    async with mock_http.client() as client:
        with pytest.raises(TranslationError) as raised:
            await DeepLTranslator(client, KEY).translate("Hello.", "uk")

    assert KEY not in str(raised.value)


async def test_the_key_can_come_from_the_env_file(
    mock_http: MockHTTP, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DEEPL_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("OTHER=1\nDEEPL_API_KEY=from-file:fx\n")
    route = mock_http.post(DEEPL_FREE_URL, reply_with("Так."))

    async with mock_http.client() as client:
        translator = translator_from_env(client, env_file)
        assert translator is not None
        await translator.translate("Yes.", "uk")

    assert route.calls[0].headers["authorization"] == "DeepL-Auth-Key from-file:fx"


async def test_the_environment_wins_over_the_env_file_and_the_file_leaks_nothing_else(
    mock_http: MockHTTP, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DEEPL_API_KEY", "from-env:fx")
    monkeypatch.delenv("OTHER", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("OTHER=1\nDEEPL_API_KEY=from-file:fx\n")
    route = mock_http.post(DEEPL_FREE_URL, reply_with("Так."))

    async with mock_http.client() as client:
        translator = translator_from_env(client, env_file)
        assert translator is not None
        await translator.translate("Yes.", "uk")

    assert route.calls[0].headers["authorization"] == "DeepL-Auth-Key from-env:fx"
    assert "OTHER" not in os.environ


@pytest.mark.parametrize("content", [None, "", "DEEPL_API_KEY=\n", "OTHER=1\n"])
async def test_no_key_means_no_translator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: str | None) -> None:
    monkeypatch.delenv("DEEPL_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    if content is not None:
        env_file.write_text(content)

    async with httpx2.AsyncClient() as client:
        assert translator_from_env(client, env_file) is None
