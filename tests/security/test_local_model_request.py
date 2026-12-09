"""Guards on the request body each local (Ollama) profile sends.

Ollama's defaults differ per model, so a profile must send its own temperature and seed or two runs
aren't comparable. Thinking is a measured dimension, so profiles that differ in it must differ on the wire.
"""

import json
from collections.abc import Iterator
from typing import Any

import httpx2
import pytest
from pydantic_ai import Agent, models

from weather_agent.model import LOCAL_SEED, PROFILES, ModelProfile, build_model

pytestmark = [pytest.mark.security, pytest.mark.anyio]

LOCAL_PROFILES = [profile for profile in PROFILES.values() if profile.provider == "ollama"]

CHAT_COMPLETION = {
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "created": 0,
    "model": "test",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
}


@pytest.fixture(autouse=True)
def _allow_mocked_model_requests() -> Iterator[None]:
    with models.override_allow_model_requests(True):
        yield


async def request_body(profile: ModelProfile) -> dict[str, Any]:
    captured: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        return httpx2.Response(200, json=CHAT_COMPLETION)

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    agent = Agent(build_model(profile, http_client=client), model_settings=profile.settings, instructions="Be brief.")
    await agent.run("What's the weather in Warsaw?")
    [request] = captured
    assert request.url.path.endswith("/chat/completions")
    body: dict[str, Any] = json.loads(request.content)
    return body


@pytest.mark.parametrize("profile", LOCAL_PROFILES, ids=lambda profile: profile.name)
async def test_local_profiles_send_their_own_sampling_settings(profile: ModelProfile) -> None:
    body = await request_body(profile)

    assert body["model"] == profile.model_name
    assert body["temperature"] == profile.settings["temperature"]
    assert body["seed"] == LOCAL_SEED


async def test_thinking_profiles_differ_on_the_wire() -> None:
    # PydanticAI drops its unified `thinking` setting for Ollama, so a profile that only set that would
    # send the same request with thinking "on" and "off". Compare what is actually sent.
    efforts = {profile.name: (await request_body(profile)).get("reasoning_effort") for profile in LOCAL_PROFILES}

    assert efforts == {
        "ollama:qwen3:4b": None,  # can't turn thinking off; keeps its default
        "ollama:granite4.2:8b": "none",
        "ollama:granite4.2:8b+thinking": "medium",
        "ollama:gemma4:26b": "none",
        "ollama:gemma4:26b+thinking": "medium",
    }
