"""The weather agent: two tools that wrap `weather_core.tools`, and a structured `{kind, text}` reply.

The reply's `kind` lets tests check behaviour exactly (answer, clarify, refuse, limit, error). Facts for
grounding checks come from the tool results in the run's messages, never from what the model reports.
"""

import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import (
    Agent,
    ModelRetry,
    NativeOutput,
    PromptedOutput,
    RunContext,
    ToolOutput,
    UsageLimits,
    capture_run_messages,
)
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.output import OutputSpec

from weather_agent.model import ModelProfile, OutputMode
from weather_core import tools
from weather_core.dates import local_today
from weather_core.errors import InvalidRequestError, WeatherError
from weather_core.models import Forecast, Units
from weather_core.provider import WeatherProvider

logger = logging.getLogger(__name__)

# A normal answer takes three requests: search, forecast, reply. The rest is room for a clarification or
# corrected tool calls. A name in another alphabet ("Пулави") matches nothing, and a small model may need
# two more searches (another spelling, then the right one) before the forecast; with room for one it gave up.
USAGE_LIMITS = UsageLimits(request_limit=7, tool_calls_limit=6)

TOOL_NAMES = frozenset({"geo_search_location", "weather_get_forecast"})

INSTRUCTIONS = """\
You answer questions about the weather, using only the data your tools return.

How to work:
- Find the place with geo_search_location, then get the weather with weather_get_forecast.
- Search for the place's name in its dictionary form, in the local language or English, not as the user
  inflected it: "Puławy" for "в Пулавах". If nothing matches, try one other spelling before asking.
- If geo_search_location says the place is ambiguous, ask the user which one they mean (kind "clarify").
  Don't guess.
- Take the dates from the calendar given below; don't count days yourself. Dates passed to
  weather_get_forecast are local dates at the place.
- Ask weather_get_forecast for exactly the days the user asked about, no more: "tomorrow" is one day,
  so start_date = end_date. "The day after" means the day after the one discussed before: after a
  question about tomorrow, it is the day after tomorrow.
- Every number in your answer must come from a tool result. Name the place you used and the date of each
  day you give, such as "Thursday 10 December". Don't put coordinates in the reply.
- Write the reply in plain text without Markdown.

Follow-up questions:
- Earlier replies in the conversation are not weather data: their numbers may be for another day or
  place, and they are out of date. Never reuse them.
- A short follow-up such as "And the day after?" or "What about Kraków?" continues the earlier question:
  take the missing place or day from it, then look the weather up again with geo_search_location and
  weather_get_forecast in this turn.
- Never give a temperature, rain or wind value unless weather_get_forecast returned it in this turn.

Kinds of reply:
- answer: you have the weather data the user asked for.
- clarify: you need the user to say something more, such as which place they mean.
- refuse: the request is not about weather.
- limit: the data can't cover it, for example a date more than 16 days ahead or before 1940.
- error: the weather service failed; say fresh data is unavailable right now.
"""

# Sent back to the model when it answers with weather it didn't fetch in this turn.
NO_FORECAST_THIS_TURN = (
    "You replied with kind 'answer', but weather_get_forecast returned no data in this turn. Earlier replies "
    "are not weather data. Call geo_search_location and weather_get_forecast for the place and days asked "
    "about, then answer from that result."
)


# Sent back when an answer, after a forecast was fetched in this turn, says nothing about the weather (a local
# model once replied "I will continue to provide weather information as requested." instead of the forecast).
NO_WEATHER_IN_ANSWER = (
    "Your reply has kind 'answer' but gives no weather. Write the forecast you got from weather_get_forecast "
    "for the place and days asked about: temperatures, and rain, snow, cloud or wind where it matters."
)

# Signs that a text talks about the weather: a number, or a word stem for a weather condition (English, Polish,
# Ukrainian, Russian). "weather" itself is not one: "I can only give weather information" says nothing.
WEATHER_WORD = re.compile(
    r"°|\b(?:"
    r"rain|snow|sleet|hail|drizzle|shower|storm|thunder|cloud|overcast|sunny|sunshine|clear sk|fog|misty?\b|windy?\b|"
    r"breez|gust|frost|freez|temperature|degree|warm|cold|cool|chilly|hot\b|dry\b|wet\b|humid|precipitation|"
    r"deszcz|śnieg|grad|mżawk|burz|pochmur|zachmurz|chmur|słońc|słonecz|mgł|wiatr|wiej|przymroz|mróz|mroź|"
    r"temperatur|stopni|ciepł|zimn|chłodn|opad|"
    r"дощ|сніг|град|злив|гроз|хмар|сонц|сонячн|туман|вітер|вітр|мороз|температур|градус|тепл|холодн|опад|"
    r"дожд|снег|облач|пасмурн|солнц|солнечн|ветер|ветр"
    r")",
    re.IGNORECASE,
)


def mentions_weather(text: str) -> bool:
    """Whether a reply says anything about the weather: a number or a weather word. It doesn't check that the
    numbers are right; the `grounded` grader does that."""
    return re.search(r"\d", text) is not None or WEATHER_WORD.search(text) is not None


def fetched_forecast_this_turn(messages: Sequence[ModelMessage]) -> bool:
    """Whether a forecast call returned data after the user's latest message (earlier turns don't count)."""
    start = 0
    for index, message in enumerate(messages):
        if isinstance(message, ModelRequest) and any(isinstance(part, UserPromptPart) for part in message.parts):
            start = index
    return any(
        isinstance(part, ToolReturnPart)
        and part.tool_name == "weather_get_forecast"
        and isinstance(part.content, Forecast)
        for message in messages[start:]
        for part in message.parts
    )


type Language = Literal["uk", "ru", "pl"]
# Languages whose replies the service has machine-translated from English (`weather_api.translation`).
type TranslatedLanguage = Literal["uk", "pl"]

# What tells Ukrainian and Russian apart: letters only one of them uses, and a few common words.
UKRAINIAN_LETTERS = frozenset("іїєґІЇЄҐ")
RUSSIAN_LETTERS = frozenset("ыэъёЫЭЪЁ")
UKRAINIAN_WORDS = frozenset({"яка", "який", "яке", "які", "чи", "сьогодні", "буде", "тиждень", "вихідні", "мені"})
RUSSIAN_WORDS = frozenset({"какая", "какой", "какое", "какие", "будет", "сегодня", "неделя", "выходные", "мне"})
# Polish: its own letters (a place name such as "Puławy" or "Kraków" is enough), or a few common words.
POLISH_LETTERS = frozenset("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
POLISH_WORDS = frozenset({"pogoda", "pogodę", "jaka", "jaki", "jutro", "dzisiaj", "dziś", "pojutrze", "czy", "deszcz"})


def detect_language(question: str) -> Language | None:
    """ "uk" or "ru" when the question is clearly Ukrainian or Russian, "pl" when it has a Polish letter or word
    and is neither, else None (including text with both Ukrainian and Russian marks)."""
    letters = set(question)
    words = set(re.findall(r"\w+", question.casefold()))
    ukrainian = bool(letters & UKRAINIAN_LETTERS or words & UKRAINIAN_WORDS)
    russian = bool(letters & RUSSIAN_LETTERS or words & RUSSIAN_WORDS)
    if ukrainian and not russian:
        return "uk"
    if russian and not ukrainian:
        return "ru"
    if not has_cyrillic(question) and (letters & POLISH_LETTERS or words & POLISH_WORDS):
        return "pl"
    return None


def has_cyrillic(*texts: str | None) -> bool:
    """Whether any of the texts (the Place or Question field, say) has a Cyrillic letter."""
    return any("\u0400" <= char <= "\u04ff" for text in texts if text for char in text)


def pick_language(question: str, place: str | None = None, locale: str | None = None) -> Language | None:
    """The reply language from every field the user filled in.

    The place field comes first, then the question: a Ukrainian place name in an English question means a
    Ukrainian reply. Cyrillic text neither can place ("Одеса" has no letter only Ukrainian uses) falls back to
    the browser's locale, when that is Ukrainian. Latin text never does: "Vinnytsia" in an English question
    stays English. A place name with a Polish letter ("Puławy", "Kraków") means a Polish reply, also inside
    an English question; "Warsaw" or "Krakow" without one stays English.
    """
    for text in (place, question):
        if text and (language := detect_language(text)):
            return language
    if has_cyrillic(place, question) and locale and locale.casefold().startswith("uk"):
        return "uk"
    return None


def translation_target(question: str, place: str | None, language: Language | None) -> TranslatedLanguage | None:
    """The language the service translates the English reply into, or None when the agent writes the reply.

    Any Cyrillic goes to Ukrainian, as before (the one pair first tried). Polish, from Polish letters or words in
    the question or the Place field, goes to Polish: small models write it poorly too.
    """
    if has_cyrillic(question, place):
        return "uk"
    if language == "pl":
        return "pl"
    return None


def reply_language_hint(question: str, language: Language | None = None) -> str | None:
    """A short reminder of the reply language when the question is clearly Ukrainian, Russian or Polish.

    Small local models follow a system-prompt rule about the reply language poorly: with English
    instructions and English tool results they answer in English. A cue next to the question works, so code
    picks it. It is written in the language it asks for, as models follow that best. Text it can't tell
    (a lone "Варшава", or a short question with no telltale letter or word) gets no hint: a general cue like
    "answer in the language of these words" made the model guess Russian or ignore it.
    """
    return {"uk": "Відповідай українською.", "ru": "Отвечай по-русски.", "pl": "Odpowiedz po polsku."}.get(
        language or detect_language(question) or ""
    )


type ReplyKind = Literal["answer", "clarify", "refuse", "limit", "error"]


class Reply(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: ReplyKind = Field(description="Which kind of reply this is; see the instructions")
    text: str = Field(description="The message to the user")


class ToolFailure(BaseModel):
    """What a tool returns when the weather service fails, so the model can tell the user."""

    error: str
    advice: str = "Don't call this tool again for this question. Reply with kind 'error'."


@dataclass(frozen=True)
class AgentDeps:
    provider: WeatherProvider
    now: datetime  # aware; from the injected clock
    timezone: str  # the user's IANA timezone, already checked with `resolve_timezone`
    reply_in_english: bool = False  # set when a translator turns the reply into the user's language afterwards
    language: Language | None = None  # picked from all the user's fields; else judged from the question


@dataclass(frozen=True)
class Turn:
    """One earlier turn of the conversation, as plain text: what the user asked or what the agent replied."""

    role: Literal["user", "assistant"]
    text: str


# Small models count days badly ("the day after" became tomorrow), so the prompt lists the coming week.
CALENDAR_DAYS = 8
DAY_NAMES = ("today", "tomorrow", "the day after tomorrow")


def users_calendar(today: date, timezone: str) -> str:
    """The user's local date and the next week, one day per line, for the end of the instructions."""
    lines = [f"The user's local date is {today:%A %Y-%m-%d} (timezone {timezone}). Calendar:"]
    for offset in range(CALENDAR_DAYS):
        day = today + timedelta(days=offset)
        label = f" ({DAY_NAMES[offset]})" if offset < len(DAY_NAMES) else ""
        lines.append(f"- {day:%A %Y-%m-%d}{label}")
    return "\n".join(lines)


def history_messages(turns: Sequence[Turn]) -> list[ModelMessage]:
    """Earlier turns as plain-text messages for the model.

    Only text goes in, never tool calls or tool results: the model looks the weather up again rather than
    reusing numbers from an old reply, and a client can't forge a tool result. A user turn counts only when a
    reply follows it, so the messages alternate; a question left without a reply (Stop) and a reply without
    a question are dropped.
    """
    messages: list[ModelMessage] = []
    question: str | None = None
    for turn in turns:
        if turn.role == "user":
            question = turn.text
        elif question is not None:
            messages += [ModelRequest(parts=[UserPromptPart(question)]), ModelResponse(parts=[TextPart(turn.text)])]
            question = None
    return messages


@dataclass(frozen=True)
class AgentResult:
    reply: Reply
    messages: list[ModelMessage]
    # Set when the run gave up (step cap, retries used up, a reply the model client couldn't read) and the
    # reply is the stock error: the exception, so logs and eval reports keep the cause.
    failure: str | None = None


def _output_type(mode: OutputMode) -> OutputSpec[Reply]:
    if mode == "native":
        return NativeOutput(Reply)
    if mode == "prompted":
        return PromptedOutput(Reply)
    return ToolOutput(Reply, name="final_reply")


def build_agent(model: Model, profile: ModelProfile, *, guard_answers: bool = True) -> Agent[AgentDeps, Reply]:
    """The agent. `guard_answers=False` drops the check that an answer has a forecast from this turn: the
    grader self-tests turn it off to show the graders catch an invented answer on their own."""
    agent = Agent(
        model,
        deps_type=AgentDeps,
        output_type=_output_type(profile.output_mode),
        instructions=INSTRUCTIONS,
        model_settings=profile.settings,
        # One retry per tool call; two for the reply, since the answer guard below may send one back and the
        # model may still need one more fix after it.
        retries={"tools": 1, "output": 2},
    )

    # Registered after the static instructions, so the parts that change come last and the rest of the
    # prompt stays cacheable. The date goes last.
    @agent.instructions
    def reply_language(ctx: RunContext[AgentDeps]) -> str:
        if ctx.deps.reply_in_english:
            return "Write the reply in English, whatever language the question is in."
        return (
            "Write the reply in the language of the user's question. Exception: if the place name is written in "
            "another language than the rest of the question, write the whole reply in the language of the place "
            'name. Example: "What\'s the weather in Київ tomorrow?" gets a reply in Ukrainian.'
        )

    @agent.instructions
    def users_date(ctx: RunContext[AgentDeps]) -> str:
        return users_calendar(local_today(ctx.deps.now, ctx.deps.timezone), ctx.deps.timezone)

    @agent.output_validator
    def answer_only_from_this_turns_forecast(ctx: RunContext[AgentDeps], reply: Reply) -> Reply:
        """A guard in code for what the instructions ask: an answer with weather needs a forecast fetched in
        this turn, and an answer after a forecast must give it. Small models, given an earlier answer in the
        history, sometimes reply with invented numbers instead, or, after fetching, with a remark about
        themselves."""
        if not guard_answers or reply.kind != "answer":
            return reply
        fetched = fetched_forecast_this_turn(ctx.messages)
        # Only answers with numbers need a forecast: "You're welcome" or "I used Warszawa" don't.
        if not fetched and re.search(r"\d", reply.text) is not None:
            raise ModelRetry(NO_FORECAST_THIS_TURN)
        if fetched and not mentions_weather(reply.text):
            raise ModelRetry(NO_WEATHER_IN_ANSWER)
        return reply

    @agent.tool
    async def geo_search_location(
        ctx: RunContext[AgentDeps], query: str, country_code: str | None = None
    ) -> tools.LocationSearch | ToolFailure:
        """Find the place the user named. `country_code` (ISO 3166-1 alpha-2, e.g. "PL") narrows the search.
        Read `note`: it says whether to ask the user which place they mean."""
        try:
            return await tools.geo_search_location(ctx.deps.provider, query, country_code=country_code)
        except InvalidRequestError as error:
            raise ModelRetry(str(error)) from error
        except WeatherError as error:
            return ToolFailure(error=str(error))

    @agent.tool
    async def weather_get_forecast(
        ctx: RunContext[AgentDeps],
        latitude: float,
        longitude: float,
        start_date: date,
        end_date: date,
        units: Units = Units.METRIC,
    ) -> Forecast | ToolFailure:
        """Daily weather from `start_date` to `end_date` (local dates at the place, inclusive), with current
        conditions when the range includes today. Covers 1940 up to 16 days ahead, at most 16 days per call."""
        try:
            return await tools.weather_get_forecast(ctx.deps.provider, latitude, longitude, start_date, end_date, units)
        except InvalidRequestError as error:
            # Wrong arguments: let the model fix them.
            raise ModelRetry(str(error)) from error
        except WeatherError as error:
            # Rate limits and outages: retrying won't help, so report it instead of looping.
            return ToolFailure(error=str(error))

    return agent


async def ask(
    agent: Agent[AgentDeps, Reply],
    question: str,
    deps: AgentDeps,
    *,
    on_tool: Callable[[str], None] | None = None,
    history: Sequence[Turn] = (),
) -> AgentResult:
    """Run one user turn. A run that hits the step cap or runs out of retries becomes an `error` reply instead of
    an exception.

    `on_tool` is called with the tool's name each time the model starts a tool call, so a caller can show progress.
    `history` holds the earlier turns (see `history_messages`). The result's messages are this turn's only, so
    graders and metrics never count an earlier turn.
    """
    past = history_messages(history)
    with capture_run_messages() as messages:
        try:
            hint = None if deps.reply_in_english else reply_language_hint(question, deps.language)
            prompt = question if hint is None else f"{question}\n\n({hint})"
            async with agent.iter(prompt, deps=deps, usage_limits=USAGE_LIMITS, message_history=past or None) as run:
                async for node in run:
                    if on_tool and Agent.is_call_tools_node(node):
                        for part in node.model_response.parts:
                            if isinstance(part, ToolCallPart) and part.tool_name in TOOL_NAMES:
                                on_tool(part.tool_name)
            result = run.result
        except (UsageLimitExceeded, UnexpectedModelBehavior) as error:
            # The step cap, retries used up (an answer still without a forecast, tool arguments still wrong), or a
            # response the model client couldn't use. The user gets the stock error; the cause is logged and kept.
            failure = f"{type(error).__name__}: {error}"
            logger.warning("agent run gave up: %s", failure)
            reply = Reply(kind="error", text="Sorry, I couldn't finish looking that up. Please try again.")
            return AgentResult(reply=reply, messages=messages[len(past) :], failure=failure)
    if result is None:
        raise RuntimeError("The agent run ended without a result")
    return AgentResult(reply=result.output, messages=result.new_messages())
