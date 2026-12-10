"""The golden cases: what to ask, and what a correct run is allowed to look like."""

from dataclasses import dataclass, field
from typing import Literal

from weather_agent.agent import ReplyKind


@dataclass(frozen=True)
class EvalInput:
    question: str
    timezone: str = "Europe/Warsaw"
    forecast_error: str | None = None  # "rate_limited" makes every forecast call fail that way


@dataclass(frozen=True)
class CaseSpec:
    kinds: frozenset[ReplyKind]  # reply kinds that count as correct
    forecast: bool | None = None  # True: must fetch a forecast; False: must not; None: either
    place: str | None = None  # the place a fetched forecast must be for
    # Accepted (start, end) date ranges as day offsets from the user's local today; empty means unchecked.
    date_offsets: tuple[tuple[int, int], ...] = ()
    # The script the reply must be written in: "cyrillic" (mostly Cyrillic letters) or "latin" (almost none).
    # It stands in for the language, which code can't tell apart without a detector.
    reply_script: Literal["cyrillic", "latin"] | None = None
    tags: frozenset[str] = field(default_factory=frozenset)
