"""Which reply language is picked from the question, the Place field and the browser locale."""

import pytest

from weather_agent.agent import pick_language, reply_language_hint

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
