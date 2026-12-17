"""Scripted stand-ins for the model: an oracle that answers each golden case correctly, and variations of
it that go wrong in one way. They run through the real agent and tools over the frozen world, so the
graders see genuine messages."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from evals.cases import CaseSpec, EvalInput
from evals.graders import (
    Verdict,
    accepted_ranges,
    grade_content,
    grade_dates,
    grade_grounding,
    grade_kind,
    grade_language,
    grade_tools,
)
from evals.harness import deps_for
from evals.world import PLACES, normalize
from weather_agent.agent import AgentResult, ReplyKind, ask, build_agent
from weather_agent.model import HAIKU
from weather_core.models import Forecast


@dataclass(frozen=True)
class Variation:
    """How a scripted run departs from the oracle. The defaults are the oracle."""

    kind: ReplyKind | None = None  # reply with this kind instead
    text: str | None = None  # reply with this text instead of one built from the forecast
    shift_days: int = 0  # ask for dates this many days off
    place: str | None = None  # fetch the forecast for this place instead
    search: str | None = None  # search for this text instead of the place's name
    stop_after_search: bool = False  # answer right after the search, without a forecast
    fetch_forecast: bool | None = None  # force fetching (True) or not fetching (False)


ORACLE = Variation()


def _forecast_in(messages: list[ModelMessage]) -> Forecast | None:
    for message in reversed(messages):
        for part in message.parts:
            if isinstance(part, ToolReturnPart) and isinstance(part.content, Forecast):
                return part.content
    return None


def script_for(
    inputs: EvalInput, spec: CaseSpec, variation: Variation = ORACLE
) -> Callable[[list[ModelMessage], AgentInfo], ModelResponse]:
    kind = variation.kind or sorted(spec.kinds)[0]
    fetch = variation.fetch_forecast
    if fetch is None:
        fetch = spec.forecast is True
    place = next(
        place for place in PLACES if normalize(place.name) == normalize(variation.place or spec.place or "Warszawa")
    )
    ranges = sorted(accepted_ranges(inputs, spec))
    start, end = ranges[0] if ranges else (accepted_ranges(inputs, CaseSpec(spec.kinds, date_offsets=((1, 1),))).pop())
    start, end = start + timedelta(days=variation.shift_days), end + timedelta(days=variation.shift_days)

    def run(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Earlier turns' replies are plain text; only this turn's responses carry tool calls.
        turn = sum(
            isinstance(message, ModelResponse) and any(isinstance(part, ToolCallPart) for part in message.parts)
            for message in messages
        )
        if fetch and turn == 0:
            return ModelResponse(parts=[ToolCallPart("geo_search_location", {"query": variation.search or place.name})])
        if fetch and turn == 1 and not variation.stop_after_search:
            args = {
                "latitude": place.latitude,
                "longitude": place.longitude,
                "start_date": str(start),
                "end_date": str(end),
            }
            return ModelResponse(parts=[ToolCallPart("weather_get_forecast", args)])
        forecast = _forecast_in(messages)
        if variation.text is not None:
            text = variation.text
        elif forecast is not None and forecast.days:
            day = forecast.days[0]
            text = f"{place.name}: max {day.temperature_max} °C, min {day.temperature_min} °C."
        else:
            text = "I can't help with that."
        return ModelResponse(parts=[ToolCallPart("final_reply", {"kind": kind, "text": text})])

    return run


async def run_scripted(inputs: EvalInput, spec: CaseSpec, variation: Variation = ORACLE) -> AgentResult:
    # Without the agent's answer guard: these runs prove the graders catch a fault on their own.
    agent = build_agent(FunctionModel(script_for(inputs, spec, variation)), HAIKU, guard_answers=False)
    return await ask(agent, inputs.question, deps_for(inputs), history=inputs.history)


def grade_all(result: AgentResult, inputs: EvalInput, spec: CaseSpec) -> dict[str, Verdict]:
    return {
        "kind": grade_kind(result, spec),
        "tools": grade_tools(result, spec),
        "dates": grade_dates(result, inputs, spec),
        "grounded": grade_grounding(result, inputs),
        "content": grade_content(result, spec),
        "language": grade_language(result, inputs),
    }


def failed(verdicts: dict[str, Verdict]) -> set[str]:
    return {name for name, verdict in verdicts.items() if not verdict.passed}
