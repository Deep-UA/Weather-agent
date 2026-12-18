"""Wiring tests for the agent: a scripted `FunctionModel` plays the LLM, so nothing here calls a model."""

from collections.abc import Callable
from datetime import UTC, date, datetime

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from tests.support.fakes import FIXTURE_DAY, PULAWY, FakeWeatherProvider
from weather_agent.agent import (
    INSTRUCTIONS,
    USAGE_LIMITS,
    AgentDeps,
    AgentResult,
    Reply,
    ToolFailure,
    Turn,
    ask,
    build_agent,
    fetched_forecast_this_turn,
    has_cyrillic,
    history_messages,
    mentions_weather,
    reply_language_hint,
)
from weather_agent.model import HAIKU, ModelProfile
from weather_core.errors import DateOutOfRangeError, RateLimitedError, UpstreamUnavailableError
from weather_core.models import Forecast

pytestmark = [pytest.mark.unit, pytest.mark.anyio]

type Script = Callable[[list[ModelMessage], AgentInfo], ModelResponse]

SEARCH = ToolCallPart("geo_search_location", {"query": "Puławy", "country_code": "PL"})
FORECAST = ToolCallPart(
    "weather_get_forecast",
    {
        "latitude": PULAWY.latitude,
        "longitude": PULAWY.longitude,
        "start_date": "2026-11-02",
        "end_date": "2026-11-02",
    },
)


def reply(kind: str, text: str) -> ToolCallPart:
    return ToolCallPart("final_reply", {"kind": kind, "text": text})


def scripted(*steps: ToolCallPart, seen: list[AgentInfo] | None = None) -> Script:
    """A model that makes the given tool calls in order, one per request, then repeats the last."""

    def run(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if seen is not None:
            seen.append(info)
        turn = sum(isinstance(message, ModelResponse) for message in messages)
        return ModelResponse(parts=[steps[min(turn, len(steps) - 1)]])

    return run


def deps_for(
    provider: FakeWeatherProvider, *, now: datetime = FIXTURE_DAY, timezone: str = "Europe/Warsaw"
) -> AgentDeps:
    return AgentDeps(provider=provider, now=now, timezone=timezone)


async def run_agent(script: Script, deps: AgentDeps, profile: ModelProfile = HAIKU) -> AgentResult:
    agent = build_agent(FunctionModel(script), profile)
    return await ask(agent, "What's the weather in Puławy tomorrow?", deps)


def tool_returns(result: AgentResult) -> list[ToolReturnPart]:
    return [part for message in result.messages for part in message.parts if isinstance(part, ToolReturnPart)]


def retried(result: AgentResult) -> list[ToolReturnPart]:
    """Tool calls that went back to the model as a retry (the tool raised `ModelRetry`)."""
    return [part for part in tool_returns(result) if part.retry is not None]


async def test_answers_after_searching_and_forecasting() -> None:
    provider = FakeWeatherProvider()

    result = await run_agent(scripted(SEARCH, FORECAST, reply("answer", "Overcast, -1 to 2 °C.")), deps_for(provider))

    assert result.reply.kind == "answer"
    assert provider.searches == ["Puławy"]
    assert provider.forecasts == [
        (PULAWY.latitude, PULAWY.longitude, date(2026, 11, 2), date(2026, 11, 2), provider.forecasts[0][4])
    ]
    # The tool results are in the run's messages, which is where grounding checks read the facts from.
    forecast = next(part.content for part in tool_returns(result) if part.tool_name == "weather_get_forecast")
    assert isinstance(forecast, Forecast)
    assert forecast.days[0].temperature_max == 2.0


async def test_instructions_end_with_the_users_local_date() -> None:
    seen: list[AgentInfo] = []
    # 23:30 UTC on the 8th is already the 9th in Tokyo: "tomorrow" must be anchored there.
    now = datetime(2026, 12, 8, 23, 30, tzinfo=UTC)

    await run_agent(
        scripted(reply("refuse", "Not weather."), seen=seen),
        deps_for(FakeWeatherProvider(), now=now, timezone="Asia/Tokyo"),
    )

    instructions = seen[0].instructions or ""
    assert INSTRUCTIONS.strip() in instructions
    assert "The user's local date is Wednesday 2026-12-09 (timezone Asia/Tokyo). Calendar:" in instructions
    assert "- Thursday 2026-12-10 (tomorrow)\n- Friday 2026-12-11 (the day after tomorrow)\n" in instructions
    assert instructions.rstrip().endswith("- Wednesday 2026-12-16")


@pytest.mark.parametrize(
    ("reply_in_english", "present", "absent"),
    [
        (False, "Write the reply in the language of the user's question.", "Write the reply in English"),
        (True, "Write the reply in English, whatever language the question is in.", "language of the user's question"),
    ],
)
async def test_exactly_one_reply_language_rule_is_sent(reply_in_english: bool, present: str, absent: str) -> None:
    seen: list[AgentInfo] = []
    deps = AgentDeps(provider=FakeWeatherProvider(), now=FIXTURE_DAY, timezone="UTC", reply_in_english=reply_in_english)

    await run_agent(scripted(reply("refuse", "Not weather."), seen=seen), deps)

    instructions = seen[0].instructions or ""
    assert present in instructions
    assert absent not in instructions


async def test_no_language_hint_is_added_when_a_translator_will_write_the_reply() -> None:
    prompts: list[str] = []

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        first = next(message for message in messages if isinstance(message, ModelRequest))
        prompts.append(next(str(part.content) for part in first.parts if isinstance(part, UserPromptPart)))
        return ModelResponse(parts=[reply("refuse", "Not weather.")])

    deps = AgentDeps(provider=FakeWeatherProvider(), now=FIXTURE_DAY, timezone="UTC", reply_in_english=True)
    await ask(build_agent(FunctionModel(script), HAIKU), "Яка погода в Пулавах завтра?", deps)

    assert prompts == ["Яка погода в Пулавах завтра?"]  # no "(Відповідай українською.)" next to "reply in English"


async def test_wrong_arguments_go_back_to_the_model_with_the_error_message() -> None:
    error = DateOutOfRangeError("Forecasts cover at most 16 days ahead; 2027-01-01 is too far.")
    provider = FakeWeatherProvider(error=error)

    result = await run_agent(
        scripted(SEARCH, FORECAST, FORECAST, reply("answer", "Overcast, -1 to 2 °C.")), deps_for(provider)
    )

    [retry] = retried(result)
    assert retry.content == str(error)
    assert len(provider.forecasts) == 2
    assert result.reply.kind == "answer"


@pytest.mark.parametrize("error", [RateLimitedError("Open-Meteo is rate limiting."), UpstreamUnavailableError("Down.")])
async def test_service_failures_become_a_tool_result_not_a_retry_or_a_crash(error: Exception) -> None:
    provider = FakeWeatherProvider(error=error)

    result = await run_agent(
        scripted(SEARCH, FORECAST, reply("error", "Weather data is unavailable.")), deps_for(provider)
    )

    assert retried(result) == []
    assert len(provider.forecasts) == 1
    failure = next(part.content for part in tool_returns(result) if part.tool_name == "weather_get_forecast")
    assert isinstance(failure, ToolFailure)
    assert failure.error == str(error)
    assert "Don't call this tool again" in failure.advice
    assert result.reply.kind == "error"


async def test_a_model_that_never_finishes_hits_the_step_cap_and_gets_an_error_reply() -> None:
    provider = FakeWeatherProvider()

    result = await run_agent(scripted(SEARCH), deps_for(provider))  # searches forever

    assert result.reply.kind == "error"
    assert USAGE_LIMITS.tool_calls_limit is not None
    assert 0 < len(provider.searches) <= USAGE_LIMITS.tool_calls_limit  # the cap, not a runaway loop
    assert result.messages  # the partial transcript is kept for diagnosis


async def test_the_reply_is_requested_as_an_output_tool_by_default() -> None:
    seen: list[AgentInfo] = []

    await run_agent(scripted(reply("refuse", "Not weather."), seen=seen), deps_for(FakeWeatherProvider()))

    assert [tool.name for tool in seen[0].function_tools] == ["geo_search_location", "weather_get_forecast"]
    assert [tool.name for tool in seen[0].output_tools] == ["final_reply"]
    schema = seen[0].output_tools[0].parameters_json_schema
    assert schema["$defs"]["ReplyKind"]["enum"] == ["answer", "clarify", "refuse", "limit", "error"]


@pytest.mark.parametrize(
    ("question", "hint"),
    [
        ("Яка погода в Пулавах завтра?", "Відповідай українською."),
        ("What's the weather in Київ tomorrow?", "Відповідай українською."),
        ("Какая погода в Москве завтра?", "Отвечай по-русски."),
        ("What's the weather in Варшава tomorrow?", None),  # Ukrainian, Russian or Bulgarian: no guess
        ("Яка погода будет в Москве, какая?", None),  # both languages in it: no guess
        ("What's the weather in Puławy tomorrow?", "Odpowiedz po polsku."),  # a Polish letter in the place name
        ("Jaka będzie pogoda w Krakowie jutro?", "Odpowiedz po polsku."),
        ("", None),
    ],
)
def test_the_reply_language_hint_is_given_only_when_the_language_is_clear(question: str, hint: str | None) -> None:
    assert reply_language_hint(question) == hint


async def _prompt_sent_for(question: str) -> str:
    prompts: list[str] = []

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        first = next(message for message in messages if isinstance(message, ModelRequest))
        prompts.append(next(str(part.content) for part in first.parts if isinstance(part, UserPromptPart)))
        return ModelResponse(parts=[reply("refuse", "Not weather.")])

    await ask(build_agent(FunctionModel(script), HAIKU), question, deps_for(FakeWeatherProvider()))
    return prompts[0]


async def test_the_hint_goes_into_the_prompt_next_to_the_question() -> None:
    assert (
        await _prompt_sent_for("Яка погода в Пулавах завтра?")
        == "Яка погода в Пулавах завтра?\n\n(Відповідай українською.)"
    )


async def test_a_question_without_a_hint_is_sent_unchanged() -> None:
    assert await _prompt_sent_for("Weather in Warsaw?") == "Weather in Warsaw?"


async def test_two_failed_searches_still_leave_room_for_the_forecast_and_the_reply() -> None:
    provider = FakeWeatherProvider()
    nothing = ToolCallPart("geo_search_location", {"query": "Пулави"})
    other_spelling = ToolCallPart("geo_search_location", {"query": "Pulavy"})

    result = await run_agent(
        scripted(nothing, other_spelling, SEARCH, FORECAST, reply("answer", "Overcast, -1 to 2 °C.")),
        deps_for(provider),
    )

    assert result.reply.kind == "answer"
    assert provider.searches == ["Пулави", "Pulavy", "Puławy"]


@pytest.mark.parametrize(
    ("texts", "expected"),
    [
        (("What's the weather in Київ?", None), True),
        (("Will it rain?", "Москва"), True),
        (("Одеса", ""), True),
        (("What's the weather in Puławy?", "Vinnytsia"), False),
        (("", None), False),
        ((), False),
    ],
)
def test_has_cyrillic_looks_at_every_field(texts: tuple[str | None, ...], expected: bool) -> None:
    assert has_cyrillic(*texts) is expected


SPRINGFIELD_TURNS = (
    Turn("user", "What's the weather tomorrow?"),
    Turn("assistant", "Which place do you mean?"),
)


def texts(messages: list[ModelMessage]) -> list[tuple[str, str]]:
    """Each user prompt and text reply in the messages, in order."""
    found = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                found.append(("user", part.content))
            elif isinstance(part, TextPart):
                found.append(("assistant", part.content))
    return found


def test_history_becomes_alternating_text_messages() -> None:
    messages = history_messages(SPRINGFIELD_TURNS)

    assert [type(message) for message in messages] == [ModelRequest, ModelResponse]
    assert texts(messages) == [("user", "What's the weather tomorrow?"), ("assistant", "Which place do you mean?")]


@pytest.mark.parametrize(
    "turns",
    [
        (Turn("assistant", "Hello!"),),  # a reply without a question
        (Turn("user", "Weather in Kraków?"),),  # a question left without a reply (Stop)
        (),
    ],
    ids=["leading-reply", "unanswered-question", "empty"],
)
def test_turns_without_a_partner_are_dropped(turns: tuple[Turn, ...]) -> None:
    assert history_messages(turns) == []


def test_a_question_without_a_reply_gives_way_to_the_next_one() -> None:
    turns = (Turn("user", "Weather in Kraków?"), *SPRINGFIELD_TURNS)

    assert texts(history_messages(turns)) == texts(history_messages(SPRINGFIELD_TURNS))


def answer_after_history(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """A model that counts only this turn's responses: earlier turns' replies are plain text."""
    turn = sum(
        isinstance(message, ModelResponse) and any(isinstance(part, ToolCallPart) for part in message.parts)
        for message in messages
    )
    steps = (SEARCH, FORECAST, reply("answer", "Overcast, -1 to 2 °C."))
    return ModelResponse(parts=[steps[min(turn, len(steps) - 1)]])


async def test_the_model_sees_earlier_turns_before_the_question() -> None:
    seen: list[list[ModelMessage]] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(list(messages))
        return answer_after_history(messages, info)

    agent = build_agent(FunctionModel(model), HAIKU)
    await ask(agent, "Lublin", deps_for(FakeWeatherProvider()), history=SPRINGFIELD_TURNS)

    assert texts(seen[0]) == [
        ("user", "What's the weather tomorrow?"),
        ("assistant", "Which place do you mean?"),
        ("user", "Lublin"),
    ]


async def test_the_result_holds_only_this_turns_messages() -> None:
    agent = build_agent(FunctionModel(answer_after_history), HAIKU)

    result = await ask(agent, "Lublin", deps_for(FakeWeatherProvider()), history=SPRINGFIELD_TURNS)

    assert result.reply.kind == "answer"
    assert texts(result.messages) == [("user", "Lublin")]


async def test_a_capped_run_with_history_keeps_only_this_turns_messages() -> None:
    agent = build_agent(FunctionModel(scripted(SEARCH)), HAIKU)  # searches forever

    result = await ask(agent, "Lublin", deps_for(FakeWeatherProvider()), history=SPRINGFIELD_TURNS)

    assert result.reply.kind == "error"
    assert texts(result.messages) == [("user", "Lublin")]


INVENTED = reply("answer", "Tomorrow in Puławy: 3.1 to 7.4 °C.")


def answers_first_then_looks_up(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """A model that answers from thin air once, then does it properly after being told off."""
    steps = (INVENTED, SEARCH, FORECAST, reply("answer", "Overcast, -1 to 2 °C."))
    turn = sum(isinstance(message, ModelResponse) for message in messages)
    return ModelResponse(parts=[steps[min(turn, len(steps) - 1)]])


async def test_an_answer_without_a_forecast_is_sent_back_to_the_model() -> None:
    provider = FakeWeatherProvider()

    result = await run_agent(answers_first_then_looks_up, deps_for(provider))

    assert result.reply == Reply(kind="answer", text="Overcast, -1 to 2 °C.")
    assert provider.searches == ["Puławy"]
    told = [part for part in retried(result) if part.tool_name == "final_reply"]
    assert len(told) == 1
    assert "weather_get_forecast returned no data in this turn" in str(told[0].content)


async def test_a_model_that_keeps_inventing_answers_gets_an_error_reply() -> None:
    result = await run_agent(scripted(INVENTED), deps_for(FakeWeatherProvider()))

    assert result.reply.kind == "error"
    assert result.messages  # kept for diagnosis


async def test_a_reply_that_is_not_an_answer_needs_no_forecast() -> None:
    result = await run_agent(scripted(reply("clarify", "Which Puławy?")), deps_for(FakeWeatherProvider()))

    assert result.reply == Reply(kind="clarify", text="Which Puławy?")


async def test_a_failed_forecast_does_not_count_as_one() -> None:
    provider = FakeWeatherProvider(error=RateLimitedError("slow down"))

    result = await run_agent(scripted(SEARCH, FORECAST, INVENTED), deps_for(provider))

    assert result.reply.kind == "error"  # it kept answering after the tool failed


async def test_a_forecast_from_an_earlier_turn_does_not_count() -> None:
    first = await run_agent(
        scripted(SEARCH, FORECAST, reply("answer", "Overcast, -1 to 2 °C.")), deps_for(FakeWeatherProvider())
    )
    later = [*first.messages, ModelRequest(parts=[UserPromptPart("And the day after?")])]

    assert fetched_forecast_this_turn(first.messages)
    assert not fetched_forecast_this_turn(later)


async def test_the_guard_can_be_turned_off_for_grader_self_tests() -> None:
    agent = build_agent(FunctionModel(scripted(INVENTED)), HAIKU, guard_answers=False)

    result = await ask(agent, "What's the weather in Puławy tomorrow?", deps_for(FakeWeatherProvider()))

    assert result.reply.kind == "answer"


async def test_an_answer_without_numbers_needs_no_forecast() -> None:
    result = await run_agent(scripted(reply("answer", "You're welcome!")), deps_for(FakeWeatherProvider()))

    assert result.reply == Reply(kind="answer", text="You're welcome!")
    assert result.failure is None


# What gemma4:26b replied on a real run, after fetching the forecast for "What about Kraków?".
SELF_TALK = reply("answer", "I will continue to provide weather information as requested.")


async def test_an_answer_with_no_weather_after_a_forecast_is_sent_back() -> None:
    result = await run_agent(
        scripted(SEARCH, FORECAST, SELF_TALK, reply("answer", "Overcast, -1 to 2 °C.")), deps_for(FakeWeatherProvider())
    )

    assert result.reply == Reply(kind="answer", text="Overcast, -1 to 2 °C.")
    told = [part for part in retried(result) if part.tool_name == "final_reply"]
    assert len(told) == 1
    assert "gives no weather" in str(told[0].content)


async def test_a_model_that_keeps_answering_without_weather_gets_an_error_reply() -> None:
    result = await run_agent(scripted(SEARCH, FORECAST, SELF_TALK), deps_for(FakeWeatherProvider()))

    assert result.reply.kind == "error"
    assert result.failure is not None


async def test_an_answer_in_words_after_a_forecast_is_enough() -> None:
    result = await run_agent(
        scripted(SEARCH, FORECAST, reply("answer", "No rain tomorrow, just clouds.")), deps_for(FakeWeatherProvider())
    )

    assert result.reply.text == "No rain tomorrow, just clouds."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Overcast, -1 to 2 °C.", True),
        ("No rain tomorrow, just clouds.", True),
        ("It will be windy and cold.", True),
        ("Jutro w Puławach będzie pochmurno.", True),
        ("Завтра в Пулавах буде хмарно.", True),
        ("Завтра в Москве пасмурно.", True),
        ("I will continue to provide weather information as requested.", False),
        ("I'm sorry, but I can only respond using my standard text format.", False),
        ("You're welcome!", False),
        ("Sorry, that was my mistake.", False),
    ],
)
def test_mentions_weather(text: str, expected: bool) -> None:
    assert mentions_weather(text) is expected


async def test_a_run_that_gives_up_keeps_the_cause_and_logs_it(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger="weather_agent.agent"):
        result = await run_agent(scripted(INVENTED), deps_for(FakeWeatherProvider()))

    assert result.reply.kind == "error"
    assert result.failure is not None
    assert result.failure.startswith("UnexpectedModelBehavior: Exceeded maximum output retries")
    assert result.failure in caplog.text


async def test_one_more_output_fix_is_allowed_after_the_guard() -> None:
    bad_kind = ToolCallPart("final_reply", {"kind": "weather", "text": "x"})
    steps = (INVENTED, SEARCH, FORECAST, bad_kind, reply("answer", "Overcast, -1 to 2 °C."))

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        turn = sum(isinstance(message, ModelResponse) for message in messages)
        return ModelResponse(parts=[steps[min(turn, len(steps) - 1)]])

    result = await run_agent(model, deps_for(FakeWeatherProvider()))

    assert result.reply == Reply(kind="answer", text="Overcast, -1 to 2 °C.")
