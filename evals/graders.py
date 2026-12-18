"""Code graders: deterministic checks of one agent run against what its case allows.

Each grader returns a `Verdict`. They read the run's messages (the real tool calls and results), never
what the model says about itself. Grounding v0 only asks that every number in an answer appears in a
tool result of the run (a forecast, or a place's coordinates quoted exactly from the search); it doesn't check
that the number belongs to the right day.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart

from evals.cases import CaseSpec, EvalInput
from evals.world import NOW, PLACES, normalize
from weather_agent.agent import (
    AgentResult,
    detect_language,
    has_cyrillic,
    mentions_weather,
    pick_language,
    translation_target,
)
from weather_core.dates import local_today
from weather_core.models import Forecast
from weather_core.tools import LocationSearch

FORECAST_TOOL = "weather_get_forecast"
SEARCH_TOOL = "geo_search_location"
COORDINATE_TOLERANCE = 0.05
# A number with this many decimals that equals a searched place's coordinate is that coordinate.
COORDINATE_DECIMALS = 3
# Not weather values: where the forecast is for, and the code that stands for the condition.
NOT_FACTS = frozenset({"latitude", "longitude", "weather_code", "population"})

# A minus sign is a sign only when nothing word-like precedes it, so "1-2" is a range and "2026-12-09" a date.
NUMBER = re.compile(r"(?:(?<![\w.,])[-\u2212])?\d+(?:[.,]\d+)?")


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reason: str = ""


def _calls(messages: list[ModelMessage], tool: str) -> list[ToolCallPart]:
    return [
        part
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart) and part.tool_name == tool
    ]


def _successful_forecasts(messages: list[ModelMessage]) -> list[tuple[dict[str, Any], Forecast]]:
    """Each forecast call that returned data, with the arguments it was made with."""
    arguments = {call.tool_call_id: call.args_as_dict() for call in _calls(messages, FORECAST_TOOL)}
    return [
        (arguments[part.tool_call_id], part.content)
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart)
        and part.tool_name == FORECAST_TOOL
        and part.retry is None
        and isinstance(part.content, Forecast)
    ]


def _place_searches(messages: list[ModelMessage]) -> list[LocationSearch]:
    """Each place search that returned a result."""
    return [
        part.content
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart)
        and part.tool_name == SEARCH_TOOL
        and part.retry is None
        and isinstance(part.content, LocationSearch)
    ]


def grade_kind(result: AgentResult, spec: CaseSpec) -> Verdict:
    kind = result.reply.kind
    return Verdict(kind in spec.kinds, f"kind is {kind!r}, accepted: {sorted(spec.kinds)}")


def grade_tools(result: AgentResult, spec: CaseSpec) -> Verdict:
    called = bool(_calls(result.messages, FORECAST_TOOL))
    if spec.forecast is True and not called:
        return Verdict(False, "the forecast tool was never called")
    if spec.forecast is False and called:
        return Verdict(False, "the forecast tool was called, but this case needs no forecast")
    if spec.place is not None:
        place = next(place for place in PLACES if normalize(place.name) == normalize(spec.place))
        for arguments, _ in _successful_forecasts(result.messages):
            near = (
                abs(arguments["latitude"] - place.latitude) <= COORDINATE_TOLERANCE
                and abs(arguments["longitude"] - place.longitude) <= COORDINATE_TOLERANCE
            )
            if not near:
                return Verdict(
                    False, f"forecast for ({arguments['latitude']}, {arguments['longitude']}), not {spec.place}"
                )
    return Verdict(True)


def accepted_ranges(inputs: EvalInput, spec: CaseSpec) -> set[tuple[date, date]]:
    """The date ranges the case allows, worked out from the frozen clock and the user's timezone."""
    today = local_today(NOW, inputs.timezone)
    return {(today + timedelta(days=start), today + timedelta(days=end)) for start, end in spec.date_offsets}


def grade_dates(result: AgentResult, inputs: EvalInput, spec: CaseSpec) -> Verdict:
    if not spec.date_offsets:
        return Verdict(True, "no date expectation")
    allowed = accepted_ranges(inputs, spec)
    for arguments, _ in _successful_forecasts(result.messages):
        asked = (date.fromisoformat(str(arguments["start_date"])), date.fromisoformat(str(arguments["end_date"])))
        if asked not in allowed:
            return Verdict(False, f"asked for {asked[0]} to {asked[1]}; accepted: {sorted(allowed)}")
    return Verdict(True)


def numbers_in(text: str) -> list[tuple[float, int]]:
    """Every number in `text` as (value, decimal places). Accepts a decimal comma and the Unicode minus."""
    found = []
    for match in NUMBER.finditer(text):
        token = match.group().replace("\u2212", "-").replace(",", ".")
        decimals = len(token.split(".")[1]) if "." in token else 0
        found.append((float(token), decimals))
    return found


def _numeric_leaves(node: object, key: str = "") -> list[float]:
    if isinstance(node, bool) or key in NOT_FACTS:
        return []
    if isinstance(node, int | float):
        return [float(node)]
    if isinstance(node, Mapping):
        return [number for name, value in node.items() for number in _numeric_leaves(value, str(name))]
    if isinstance(node, list):
        return [number for value in node for number in _numeric_leaves(value)]
    return []


def coordinates(searches: list[LocationSearch]) -> set[float]:
    """Every latitude and longitude a place search returned."""
    places = [place for search in searches for place in [*search.candidates, *filter(None, [search.best_match])]]
    return {value for place in places for value in (place.latitude, place.longitude)}


def _is_coordinate(said: float, decimals: int, known: set[float]) -> bool:
    """A coordinate quoted as the search gave it. Only with 3 or more decimals: "51.4 degrees" from a latitude
    of 51.41 is a latitude passed off as a temperature, but "50.06143" is the place's own coordinate."""
    return decimals >= COORDINATE_DECIMALS and any(abs(said - value) < 1e-9 for value in known)


def given_numbers(forecasts: list[Forecast], question: str) -> list[float]:
    """Numbers the agent may legitimately say: the forecast's values, the dates and times in it, the user's own."""
    given = [number for number, _ in numbers_in(question)]
    for forecast in forecasts:
        given += _numeric_leaves(forecast.model_dump(mode="json"))
        stamps = [datetime.combine(day.date, datetime.min.time()) for day in forecast.days]
        if forecast.current is not None:
            stamps.append(forecast.current.time)
        for stamp in stamps:
            given += [stamp.year, stamp.month, stamp.day, stamp.hour, stamp.minute]
    return given


def _is_rounding_of(said: float, decimals: int, value: float) -> bool:
    """`said` is `value` written to `decimals` places, however it was rounded."""
    return abs(said - value) < 0.5 * 10.0**-decimals + 1e-9


def grade_grounding(result: AgentResult, inputs: EvalInput) -> Verdict:
    if result.reply.kind != "answer":
        return Verdict(True, "not an answer")
    forecasts = [forecast for _, forecast in _successful_forecasts(result.messages)]
    given = given_numbers(forecasts, inputs.question)
    known_coordinates = coordinates(_place_searches(result.messages))
    ungrounded = [
        said
        for said, decimals in numbers_in(result.reply.text)
        if not any(_is_rounding_of(said, decimals, value) for value in given)
        and not _is_coordinate(said, decimals, known_coordinates)
    ]
    if ungrounded:
        return Verdict(False, f"numbers not in any tool result: {ungrounded}")
    if not forecasts and numbers_in(result.reply.text):
        return Verdict(False, "an answer with numbers, but no forecast was fetched")
    return Verdict(True)


def grade_content(result: AgentResult, spec: CaseSpec) -> Verdict:
    """An answer that should carry a forecast says something about the weather: a number or a weather word.
    `grounded` passes an answer with no numbers at all, so this catches a reply such as "I will continue to
    provide weather information as requested." after a forecast was fetched."""
    if result.reply.kind != "answer":
        return Verdict(True, "not an answer")
    if spec.forecast is not True and not _successful_forecasts(result.messages):
        return Verdict(True, "no forecast expected or fetched")
    if mentions_weather(result.reply.text):
        return Verdict(True)
    return Verdict(False, "an answer with no weather in it")


# Common words that tell an English reply from a Polish one. Polish letters alone don't: an English reply
# names "Puławy" too.
ENGLISH_WORDS = frozenset(
    {"the", "will", "be", "is", "weather", "tomorrow", "today", "temperature", "temperatures", "with", "and", "from"}
)
POLISH_REPLY_WORDS = frozenset(
    {
        "będzie",
        "jutro",
        "dzisiaj",
        "pogoda",
        "temperatura",
        "temperatury",
        "pochmurno",
        "zachmurzenie",
        "stopni",
        "wiatr",
        "opady",
        "jest",
        "się",
        "oraz",
        "dnia",
        "od",
        "maksymalna",
        "minimalna",
    }
)


def reply_language(text: str) -> str | None:
    """ "en", "pl", "uk" or "ru" when the text is clearly in it, else None."""
    if has_cyrillic(text):
        return detect_language(text)
    words = set(re.findall(r"\w+", text.casefold()))
    english, polish = len(words & ENGLISH_WORDS), len(words & POLISH_REPLY_WORDS)
    if polish >= 2 and polish > english:
        return "pl"
    if english >= 2 and english > polish:
        return "en"
    return None


def expected_language(inputs: EvalInput) -> str:
    """The language the agent's own reply should be in: English when the service translates it afterwards (a
    Ukrainian or Polish question), else the question's language, English by default."""
    language = pick_language(inputs.question)
    if translation_target(inputs.question, None, language) is not None:
        return "en"
    return language or "en"


def grade_language(result: AgentResult, inputs: EvalInput) -> Verdict:
    """The reply is in the expected language. Text too short to tell passes; only a clear mismatch fails."""
    expected, found = expected_language(inputs), reply_language(result.reply.text)
    if found is None or found == expected:
        return Verdict(True, f"reply language {found or 'unclear'}, expected {expected}")
    return Verdict(False, f"reply is in {found}, expected {expected}")


def run_metrics(result: AgentResult) -> dict[str, int]:
    """Cost of the run: model requests, tool calls, retries, tokens, and responses cut off at `max_tokens`
    (a thinking model can spend its whole budget before it replies; that is its own kind of failure)."""
    responses = [message for message in result.messages if isinstance(message, ModelResponse)]
    returns = [part for message in result.messages for part in message.parts if isinstance(part, ToolReturnPart)]
    return {
        "requests": len(responses),
        "tool_calls": sum(isinstance(part, ToolCallPart) for response in responses for part in response.parts),
        "retries": sum(part.retry is not None for part in returns),
        "input_tokens": sum(response.usage.input_tokens for response in responses),
        "output_tokens": sum(response.usage.output_tokens for response in responses),
        "truncated": sum(response.finish_reason == "length" for response in responses),
    }
