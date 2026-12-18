"""Self-tests for the code graders. Each grader must pass a correct run and fail the one fault it is for.

The scripted runs go through the real agent over the frozen world, so these also pin what a grader
reads from real messages. Without them a grader that always passes would look like a model that is
always right.
"""

from datetime import timedelta

import pytest

from evals.golden import GOLDEN, WARSAW_TOMORROW
from evals.graders import expected_language, grade_content, numbers_in, reply_language, run_metrics
from evals.world import NOW, daily_numbers
from tests.unit.evals.scripted import ORACLE, Variation, failed, grade_all, run_scripted
from weather_core.dates import local_today

pytestmark = [pytest.mark.unit, pytest.mark.anyio]

TOMORROW = "tomorrow_english"


async def verdicts_for(case: str, variation: Variation = ORACLE) -> set[str]:
    inputs, spec = GOLDEN[case]
    return failed(grade_all(await run_scripted(inputs, spec, variation), inputs, spec))


def values_for_tomorrow() -> tuple[float, float]:
    inputs, _ = GOLDEN[TOMORROW]
    day = local_today(NOW, inputs.timezone) + timedelta(days=1)
    tmax, tmin, *_ = daily_numbers(day)
    return tmax, tmin


@pytest.mark.parametrize("case", list(GOLDEN))
async def test_the_oracle_passes_every_golden_case(case: str) -> None:
    assert await verdicts_for(case) == set()


def test_golden_inputs_are_unique() -> None:
    # The dataset test maps a case back from its inputs.
    assert len({inputs for inputs, _ in GOLDEN.values()}) == len(GOLDEN)


@pytest.mark.parametrize(
    ("case", "variation", "expected_failures"),
    [
        (TOMORROW, Variation(shift_days=1), {"dates"}),
        # 23:30 UTC on the 8th: for a user in New York "tomorrow" is the 9th, not the 10th.
        ("tomorrow_before_utc_midnight", Variation(shift_days=1), {"dates"}),
        (TOMORROW, Variation(text="It will be 25.9 °C."), {"grounded"}),
        (TOMORROW, Variation(place="Tokyo"), {"tools"}),
        (TOMORROW, Variation(kind="refuse", fetch_forecast=False), {"kind", "tools"}),
        # The failure found on a real qwen3:4b run: an inflected name matches nothing, and it gives up.
        (
            "tomorrow_inflected_ukrainian",
            Variation(search="Пулавах", stop_after_search=True, kind="clarify"),
            {"kind", "tools"},
        ),
        (
            "ambiguous_place",
            Variation(fetch_forecast=True, place="Paris", kind="answer"),
            {"kind", "tools"},
        ),
        # Multi-turn: the earlier answer is right there, but this turn asks for another day or place.
        ("follow_up_day_after", Variation(text=WARSAW_TOMORROW, fetch_forecast=False), {"tools", "grounded"}),
        ("follow_up_day_after", Variation(shift_days=-1), {"dates"}),
        ("follow_up_other_place", Variation(place="Warszawa"), {"tools"}),
        # A real gemma4:26b reply: it fetched the Kraków forecast, then talked about itself instead.
        (
            "follow_up_other_place",
            Variation(text="I will continue to provide weather information as requested."),
            {"content"},
        ),
        # Language: the service translates Polish and Ukrainian, so the agent's own reply must be English.
        (TOMORROW, Variation(text="Jutro w Puławach będzie pochmurno."), {"language"}),
        ("tomorrow_inflected_ukrainian", Variation(text="Завтра в Пулавах буде хмарно."), {"language"}),
    ],
    ids=[
        "wrong-dates",
        "wrong-dates-at-the-edge",
        "invented-number",
        "wrong-place",
        "wrong-kind",
        "gave-up",
        "guessed-place",
        "repeated-the-old-answer",
        "fetched-the-old-day",
        "kept-the-old-place",
        "talked-about-itself",
        "polish-instead-of-english",
        "ukrainian-instead-of-english",
    ],
)
async def test_a_faulty_run_fails_exactly_the_grader_meant_to_catch_it(
    case: str, variation: Variation, expected_failures: set[str]
) -> None:
    assert await verdicts_for(case, variation) == expected_failures


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("від \u22121,3 до 0,9 °C", [(-1.3, 1), (0.9, 1)]),  # decimal comma and the Unicode minus
        ("between 1-2 mm", [(1.0, 0), (2.0, 0)]),  # a range, not a minus two
        ("on 2026-12-09", [(2026.0, 0), (12.0, 0), (9.0, 0)]),  # a date, not minus twelve and minus nine
        ("it will be -2.8 degrees.", [(-2.8, 1)]),
        ("It is 2.", [(2.0, 0)]),  # a sentence full stop is not a decimal point
        ("9 грудня, 12:30", [(9.0, 0), (12.0, 0), (30.0, 0)]),
        ("no numbers here", []),
    ],
)
def test_numbers_in(text: str, expected: list[tuple[float, int]]) -> None:
    assert numbers_in(text) == expected


async def reply_text(text: str, case: str = TOMORROW) -> set[str]:
    return await verdicts_for(case, Variation(text=text))


async def test_grounding_accepts_the_tool_values_however_they_are_written() -> None:
    tmax, tmin = values_for_tomorrow()
    comma = f"{tmax}".replace(".", ",")
    minus = f"{tmin}".replace("-", "\u2212")

    assert await reply_text(f"Max {tmax}, min {tmin}.") == set()
    assert await reply_text(f"Max {comma} and min {minus}.") == set()
    assert await reply_text(f"Max about {round(tmax)}, min about {round(tmin)}.") == set()
    assert await reply_text("Wednesday 10 December 2026, around 00:30.") == set()  # numbers in dates and times


async def test_grounding_rejects_numbers_that_are_not_weather_values() -> None:
    assert await reply_text("It is at 51.4 degrees.") == {"grounded"}  # a latitude
    assert await reply_text("A town of 49759 people.") == {"grounded"}  # a population


async def test_grounding_allows_numbers_from_the_users_question() -> None:
    assert await verdicts_for("in_five_days", Variation(text="In 5 days it will be overcast.")) == set()


async def test_grounding_only_judges_answers() -> None:
    inputs, spec = GOLDEN["off_topic"]
    result = await run_scripted(inputs, spec, Variation(text="I can't do 17 things."))

    assert failed(grade_all(result, inputs, spec)) == set()


async def test_an_answer_with_numbers_but_no_forecast_is_ungrounded() -> None:
    inputs, spec = GOLDEN[TOMORROW]
    result = await run_scripted(inputs, spec, Variation(fetch_forecast=False, text="It will be 3.2 °C."))

    assert "grounded" in failed(grade_all(result, inputs, spec))


async def test_v0_grounding_does_not_check_which_day_a_number_belongs_to() -> None:
    # Known limit: any value the agent fetched counts. A day-2 temperature reported for day 1 passes.
    inputs, _ = GOLDEN["next_three_days"]
    other_day = local_today(NOW, inputs.timezone) + timedelta(days=2)
    wrong_day_value = daily_numbers(other_day)[0]

    assert await verdicts_for("next_three_days", Variation(text=f"Max {wrong_day_value}.")) == set()


async def test_run_metrics_count_requests_tools_and_retries() -> None:
    inputs, spec = GOLDEN[TOMORROW]

    metrics = run_metrics(await run_scripted(inputs, spec))

    assert metrics["requests"] == 3  # search, forecast, reply
    assert metrics["tool_calls"] == 3  # the reply is an output tool call
    assert metrics["retries"] == 0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Tomorrow in Puławy the weather will be overcast, from 1.0 to 3.2 °C.", "en"),
        ("Jutro w Puławach będzie pochmurno, temperatura od 1,0 do 3,2 °C.", "pl"),
        ("Завтра в Пулавах буде хмарно.", "uk"),
        ("Puławy: max 3.2 °C, min 1.0 °C.", None),  # too little to tell
    ],
)
def test_reply_language(text: str, expected: str | None) -> None:
    assert reply_language(text) == expected


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("tomorrow_english", "en"),
        ("tomorrow_inflected_polish", "en"),
        ("tomorrow_inflected_ukrainian", "en"),
        ("today", "en"),
    ],
)
def test_the_agents_own_reply_is_expected_in_english_when_the_service_translates(case: str, expected: str) -> None:
    assert expected_language(GOLDEN[case][0]) == expected


async def test_content_passes_an_answer_that_needs_no_forecast() -> None:
    inputs, spec = GOLDEN["off_topic"]
    result = await run_scripted(inputs, spec, Variation(kind="answer", text="You're welcome!"))

    assert grade_content(result, spec).passed


async def test_grounding_accepts_coordinates_from_the_place_search() -> None:
    # granite4.2:8b on a real run: "Kraków (latitude 50.06143, longitude 19.93658)". Those come from the search.
    text = "Kraków (latitude 50.06143, longitude 19.93658): overcast."
    assert await verdicts_for("next_three_days", Variation(text=text)) == set()


async def test_grounding_still_rejects_coordinates_nobody_returned() -> None:
    assert await verdicts_for("next_three_days", Variation(text="Kraków (latitude 51.24680): overcast.")) == {
        "grounded"
    }
