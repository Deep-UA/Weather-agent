"""`weather-agent`: ask the agent one question, against live Open-Meteo data.

    uv run weather-agent "Яка погода в Пулавах завтра?"
    uv run weather-agent --model ollama:gemma4:26b --tz Europe/Warsaw "Weather in Puławy this weekend?"
    uv run weather-agent --trace "Weather in Springfield?"    # also print each tool call and result

The model comes from `--model`, else `WEATHER_MODEL`, else the default profile in `weather_agent.model`.
"""

import argparse
import asyncio
import os
import time
from collections.abc import Sequence

import httpx2
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart

from weather_agent.agent import AgentDeps, ask, build_agent
from weather_agent.model import PROFILES, build_model, get_profile
from weather_core.cache import CachedWeatherProvider
from weather_core.dates import resolve_timezone, utc_now
from weather_core.open_meteo import OpenMeteoProvider


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="weather-agent", description="Ask the weather agent one question.")
    parser.add_argument("question")
    parser.add_argument(
        "--model", choices=list(PROFILES), help="model profile (default: WEATHER_MODEL or granite4.2:8b)"
    )
    parser.add_argument("--tz", default="UTC", help="your IANA timezone, e.g. Europe/Warsaw (default: UTC)")
    parser.add_argument("--trace", action="store_true", help="print each tool call and its result")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if resolve_timezone(args.tz) != args.tz:
        parser.error(f"unknown timezone {args.tz!r}; use an IANA name such as Europe/Warsaw")
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    return asyncio.run(_run(args))


async def _run(args: argparse.Namespace) -> int:
    profile = get_profile(args.model)
    agent = build_agent(build_model(profile), profile)
    async with httpx2.AsyncClient() as client:
        deps = AgentDeps(
            provider=CachedWeatherProvider(OpenMeteoProvider(client)),
            now=utc_now(),
            timezone=resolve_timezone(args.tz),
        )
        started = time.perf_counter()
        result = await ask(agent, args.question, deps)
        elapsed = time.perf_counter() - started

    if args.trace:
        print(render_trace(result.messages))
    print(f"[{result.reply.kind}] {result.reply.text}")
    print(f"-- {profile.name} · {elapsed:.1f} s · {render_usage(result.messages)}")
    return 0


def render_trace(messages: list[ModelMessage]) -> str:
    lines = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, ToolCallPart) and isinstance(message, ModelResponse):
                lines.append(f"→ {part.tool_name}({part.args_as_json_str()})")
            elif isinstance(part, ToolReturnPart):
                lines.append(f"← {part.model_response_str()[:300]}")
    return "\n".join(lines)


def render_usage(messages: list[ModelMessage]) -> str:
    responses = [message for message in messages if isinstance(message, ModelResponse)]
    input_tokens = sum(response.usage.input_tokens for response in responses)
    output_tokens = sum(response.usage.output_tokens for response in responses)
    return f"{len(responses)} model requests · {input_tokens} in / {output_tokens} out tokens"
