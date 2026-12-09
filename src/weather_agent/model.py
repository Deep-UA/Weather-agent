"""The one place models and their request settings are defined: a registry of named profiles.

Pick a profile with `WEATHER_MODEL` (default `ollama:granite4.2:8b`). Comparing models means running the same
cases under different profiles, so everything that changes a model's behaviour lives in its profile.

Claude Haiku 5.5 rejects `temperature`, `top_p` and `top_k`, and from API version 2026-10-21 every Claude
model does, so the Anthropic profile sets none of them. Local models are the opposite: Ollama's defaults
differ per model (gemma 1.0, qwen 0.6), so each local profile sets temperature and seed explicitly to
keep runs comparable.

Ollama's OpenAI-compatible endpoint ignores `num_ctx` in a request and defaults to a 4096-token context,
too small for the instructions, tools and a forecast. Each local profile therefore points at a tag built
from `ollama/*.Modelfile`, which sets the context length (see `ollama/README.md`).
"""

import os
from dataclasses import dataclass
from typing import Literal

import httpx2
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.ollama import OllamaProvider
from pydantic_ai.settings import ModelSettings

DEFAULT_PROFILE = "ollama:granite4.2:8b"
OLLAMA_BASE_URL = "http://localhost:11434/v1"
LOCAL_SEED = 7

type OutputMode = Literal["tool", "native", "prompted"]


@dataclass(frozen=True)
class ModelProfile:
    name: str
    provider: Literal["anthropic", "ollama"]
    model_name: str
    settings: ModelSettings
    # How the structured reply is requested: an output tool, the provider's JSON-schema mode, or
    # instructions in the prompt. Small models differ in which one they get right.
    output_mode: OutputMode = "tool"


HAIKU = ModelProfile(
    name="anthropic:haiku",
    provider="anthropic",
    model_name="claude-haiku-5-5",
    settings=AnthropicModelSettings(
        # A two-tool weather lookup doesn't need reasoning; disabling thinking saves latency and output
        # tokens. Haiku 5.5 accepts disabled thinking only at effort `high` or below.
        anthropic_thinking={"type": "disabled"},
        # Haiku 5.5 defaults to `medium`; set it explicitly so a default change can't move it.
        anthropic_effort="medium",
        max_tokens=1024,
        # The system prompt and tool definitions repeat on every request, so cache them.
        anthropic_cache_instructions=True,
        anthropic_cache_tool_definitions=True,
    ),
)


def _local(name: str, tag: str, *, temperature: float, thinking: Literal["none", "medium"] | None) -> ModelProfile:
    """A local profile. `thinking` is sent as `reasoning_effort`: Ollama's OpenAI endpoint turns thinking off
    for "none" and ignores the unified `thinking` setting and a `think` field. `None` keeps the model's default."""
    settings = OpenAIChatModelSettings(temperature=temperature, seed=LOCAL_SEED, max_tokens=4096)
    if thinking is not None:
        settings["openai_reasoning_effort"] = thinking
    return ModelProfile(name=name, provider="ollama", model_name=tag, settings=settings)


PROFILES: dict[str, ModelProfile] = {
    profile.name: profile
    for profile in (
        HAIKU,
        # qwen3:4b can't turn thinking off: asked to, it writes its reasoning into the answer instead.
        # 0.6 is Qwen's recommended temperature for thinking mode.
        _local("ollama:qwen3:4b", "weather-qwen3:4b", temperature=0.6, thinking=None),
        # Granite and gemma think by default and can switch it off; each is a profile with and without.
        _local("ollama:granite4.2:8b", "weather-granite4.2:8b", temperature=1.0, thinking="none"),
        _local("ollama:granite4.2:8b+thinking", "weather-granite4.2:8b", temperature=1.0, thinking="medium"),
        _local("ollama:gemma4:26b", "weather-gemma4:26b", temperature=1.0, thinking="none"),
        _local("ollama:gemma4:26b+thinking", "weather-gemma4:26b", temperature=1.0, thinking="medium"),
    )
}


def get_profile(name: str | None = None) -> ModelProfile:
    """The profile called `name`, else the one `WEATHER_MODEL` names, else the default."""
    name = name or os.getenv("WEATHER_MODEL") or DEFAULT_PROFILE
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"Unknown model profile {name!r}. Known profiles: {', '.join(PROFILES)}") from None


def build_model(
    profile: ModelProfile, *, api_key: str | None = None, http_client: httpx2.AsyncClient | None = None
) -> Model:
    """Build the profile's model. Tests pass an `http_client` with a mock transport."""
    if profile.provider == "anthropic":
        return AnthropicModel(profile.model_name, provider=AnthropicProvider(api_key=api_key, http_client=http_client))
    base_url = os.getenv("OLLAMA_BASE_URL") or OLLAMA_BASE_URL
    provider = OllamaProvider(base_url=base_url, api_key=api_key, http_client=http_client)
    return OpenAIChatModel(profile.model_name, provider=provider)
