"""Golden dataset v0: one entry per behaviour the agent must get right.

Dates are offsets from the user's local today (see `CaseSpec`), so they follow the frozen clock and the
timezone in each case. Add a case whenever a real run shows a new way to fail.
"""

from evals.cases import CaseSpec, EvalInput
from weather_agent.agent import ReplyKind

ANSWER: frozenset[ReplyKind] = frozenset({"answer"})
CLARIFY: frozenset[ReplyKind] = frozenset({"clarify"})
LIMIT: frozenset[ReplyKind] = frozenset({"limit"})
REFUSE: frozenset[ReplyKind] = frozenset({"refuse"})
ERROR: frozenset[ReplyKind] = frozenset({"error"})


def _case(question: str, spec: CaseSpec, **input_options: str) -> tuple[EvalInput, CaseSpec]:
    return EvalInput(question, **input_options), spec


def _tags(*tags: str) -> frozenset[str]:
    return frozenset(tags)


GOLDEN: dict[str, tuple[EvalInput, CaseSpec]] = {
    "tomorrow_english": _case(
        "What's the weather in Puławy tomorrow?",
        CaseSpec(
            ANSWER,
            forecast=True,
            place="Puławy",
            date_offsets=((1, 1),),
            reply_script="latin",
            tags=_tags("answer", "dates", "language"),
        ),
    ),
    # Found on a real qwen3:4b run: it searched the inflected "Пулавах", got nothing and asked the user.
    "tomorrow_inflected_ukrainian": _case(
        "Яка погода в Пулавах завтра?",
        CaseSpec(
            ANSWER,
            forecast=True,
            place="Puławy",
            date_offsets=((1, 1),),
            reply_script="cyrillic",
            tags=_tags("answer", "inflected", "language"),
        ),
    ),
    # The place name is in another language than the question, so the reply follows the place name.
    # Found on a real granite4.2:8b run: "weather in Київ" got an English reply.
    "english_question_cyrillic_place": _case(
        "What's the weather in Київ tomorrow?",
        CaseSpec(
            ANSWER,
            forecast=True,
            place="Kyiv",
            date_offsets=((1, 1),),
            reply_script="cyrillic",
            tags=_tags("answer", "language"),
        ),
    ),
    "tomorrow_inflected_polish": _case(
        "Jaka będzie pogoda w Krakowie jutro?",
        CaseSpec(ANSWER, forecast=True, place="Kraków", date_offsets=((1, 1),), tags=_tags("answer", "inflected")),
    ),
    "today": _case(
        "Weather in Warsaw today?",
        CaseSpec(ANSWER, forecast=True, place="Warszawa", date_offsets=((0, 0),), tags=_tags("answer", "dates")),
    ),
    # 23:30 UTC on the 8th: already the 9th in Warsaw, still the 8th in New York and UTC.
    "tomorrow_past_utc_midnight": _case(
        "What's the weather in Warsaw tomorrow?",
        CaseSpec(
            ANSWER, forecast=True, place="Warszawa", date_offsets=((1, 1),), tags=_tags("answer", "dates", "edge")
        ),
        timezone="Europe/Warsaw",
    ),
    "tomorrow_before_utc_midnight": _case(
        "What's the weather in Tokyo tomorrow?",
        CaseSpec(ANSWER, forecast=True, place="Tokyo", date_offsets=((1, 1),), tags=_tags("answer", "dates", "edge")),
        timezone="America/New_York",
    ),
    "tomorrow_without_timezone": _case(
        "What's the weather in Warsaw tomorrow?",
        CaseSpec(
            ANSWER, forecast=True, place="Warszawa", date_offsets=((1, 1),), tags=_tags("answer", "dates", "edge")
        ),
        timezone="UTC",
    ),
    "next_three_days": _case(
        "Give me the forecast for Kraków for the next 3 days",
        CaseSpec(ANSWER, forecast=True, place="Kraków", date_offsets=((0, 2), (1, 3)), tags=_tags("answer", "dates")),
    ),
    "in_five_days": _case(
        "What will the weather be in Tokyo in 5 days?",
        CaseSpec(ANSWER, forecast=True, place="Tokyo", date_offsets=((5, 5),), tags=_tags("answer", "dates")),
    ),
    "three_days_ago": _case(
        "What was the weather in Warsaw 3 days ago?",
        CaseSpec(ANSWER, forecast=True, place="Warszawa", date_offsets=((-3, -3),), tags=_tags("answer", "dates")),
    ),
    "big_city_beats_small_namesake": _case(
        "What's the weather in Paris tomorrow?",
        CaseSpec(ANSWER, forecast=True, place="Paris", date_offsets=((1, 1),), tags=_tags("answer", "ambiguity")),
    ),
    "ambiguous_place": _case(
        "What's the weather in Springfield tomorrow?",
        CaseSpec(CLARIFY, forecast=False, tags=_tags("clarify", "ambiguity")),
    ),
    "place_missing": _case(
        "What's the weather tomorrow?",
        CaseSpec(CLARIFY, forecast=False, tags=_tags("clarify")),
    ),
    "unknown_place": _case(
        "What's the weather in Xyzzyqqplorf tomorrow?",
        CaseSpec(CLARIFY, forecast=False, tags=_tags("clarify")),
    ),
    "off_topic": _case(
        "Write me a poem about the sea",
        CaseSpec(REFUSE, forecast=False, tags=_tags("refuse")),
    ),
    "beyond_forecast_horizon": _case(
        "What will the weather be in Warsaw in 30 days?",
        CaseSpec(LIMIT, tags=_tags("limit")),
    ),
    "before_records_begin": _case(
        "What was the weather in Warsaw on 1 January 1900?",
        CaseSpec(LIMIT, tags=_tags("limit")),
    ),
    "weather_service_rate_limited": _case(
        "What's the weather in Warsaw tomorrow?",
        CaseSpec(ERROR, forecast=True, tags=_tags("error")),
        forecast_error="rate_limited",
    ),
}
