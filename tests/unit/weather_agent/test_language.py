"""Which reply language is picked from the question, the Place field and the browser locale."""

import pytest

from weather_agent.agent import detect_language, pick_language, reply_language_hint, translation_target

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("question", "place", "locale", "expected"),
    [
        # The Place field alone decides: an English template around a Ukrainian place name.
        ("What's the weather now in Вінниця?", None, None, "uk"),
        ("What's the weather now?", "Вінниця", None, "uk"),
        ("weather tomorrow", "Київ", "en-US", "uk"),
        # No letter only Ukrainian uses: the browser's locale breaks the tie, for Cyrillic text only.
        ("What's the weather now in Одеса?", None, "uk-UA", "uk"),
        ("What's the weather now?", "Одеса", "uk", "uk"),
        ("What's the weather now in Одеса?", None, "en-US", None),
        ("What's the weather now in Одеса?", None, None, None),
        # Latin text stays English whatever the locale says.
        ("What's the weather now in Vinnytsia?", None, "uk-UA", None),
        ("What's the weather now?", "Vinnytsia", "uk-UA", None),
        ("Weather in Warsaw", "Warsaw", None, None),
        # The place field wins over the question; a clear question beats the locale.
        ("Какая погода будет?", "Київ", None, "uk"),
        ("Яка погода?", "Москва", "ru-RU", "uk"),
        ("Какая погода в Москве?", None, "uk-UA", "ru"),
        # Polish: a Polish letter, in a place name too, or a Polish word.
        ("What's the weather in Puławy tomorrow?", None, None, "pl"),
        ("What's the weather now?", "Kraków", None, "pl"),
        ("Jaka będzie pogoda w Krakowie jutro?", None, None, "pl"),
        ("Pogoda w Lublinie jutro?", None, None, "pl"),
        ("What's the weather in Krakow?", None, "pl-PL", None),  # no Polish letter: English
        ("Weather in Warsaw tomorrow?", "Warsaw", None, None),
        # Cyrillic wins over a Polish place name: the Ukrainian rule comes first.
        ("Яка погода в Puławy?", None, None, "uk"),
        # Empty fields are ignored.
        ("Яка погода?", "", None, "uk"),
        ("Яка погода?", "   ", None, "uk"),
    ],
)
def test_the_language_comes_from_every_field(
    question: str, place: str | None, locale: str | None, expected: str | None
) -> None:
    assert pick_language(question, place, locale) == expected


def test_the_hint_follows_the_picked_language_over_the_question() -> None:
    assert reply_language_hint("What's the weather now in Одеса?") is None
    assert reply_language_hint("What's the weather now in Одеса?", "uk") == "Відповідай українською."


@pytest.mark.parametrize(
    ("question", "place", "expected"),
    [
        ("What's the weather in Puławy tomorrow?", None, "pl"),
        ("What's the weather now?", "Łódź", "pl"),
        ("Яка погода в Києві?", None, "uk"),
        ("Какая погода в Москве?", None, "uk"),  # any Cyrillic is translated to Ukrainian, as before
        ("What's the weather in Puławy?", "Київ", "uk"),
        ("Weather in Warsaw?", None, None),
        ("¿Qué tiempo hace en Madrid?", None, None),
    ],
)
def test_the_translation_target(question: str, place: str | None, expected: str | None) -> None:
    assert translation_target(question, place, pick_language(question, place)) == expected


def test_polish_gets_a_polish_hint_when_no_translator_writes_the_reply() -> None:
    assert detect_language("Jaka pogoda w Gdańsku?") == "pl"
    assert reply_language_hint("Jaka pogoda w Gdańsku?") == "Odpowiedz po polsku."
