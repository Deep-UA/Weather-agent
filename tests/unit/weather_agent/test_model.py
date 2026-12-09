import re
from pathlib import Path

import pytest

from weather_agent.model import DEFAULT_PROFILE, PROFILES, ModelProfile, get_profile

pytestmark = pytest.mark.unit

MODELFILES = Path(__file__).resolve().parents[3] / "ollama"
# Ollama's default is 4096; the instructions, tool definitions and a forecast need far more.
MIN_CONTEXT = 8192


def test_the_default_profile_exists() -> None:
    assert get_profile().name == DEFAULT_PROFILE


def test_weather_model_selects_a_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEATHER_MODEL", "anthropic:haiku")

    assert get_profile().name == "anthropic:haiku"
    assert get_profile("ollama:gemma4:26b").name == "ollama:gemma4:26b"  # an explicit name wins


def test_an_unknown_profile_lists_the_known_ones() -> None:
    with pytest.raises(ValueError, match=r"Unknown model profile 'nope'.*ollama:qwen3:4b"):
        get_profile("nope")


def test_only_anthropic_free_profiles_set_sampling_parameters() -> None:
    for profile in PROFILES.values():
        has_sampling = any(key in profile.settings for key in ("temperature", "top_p", "top_k"))
        assert has_sampling == (profile.provider == "ollama"), profile.name


@pytest.mark.parametrize("profile", [p for p in PROFILES.values() if p.provider == "ollama"], ids=lambda p: p.name)
def test_every_local_tag_is_built_from_a_modelfile_with_a_big_enough_context(profile: ModelProfile) -> None:
    stem = profile.model_name.removeprefix("weather-").replace(":", "-")
    modelfile = (MODELFILES / f"{stem}.Modelfile").read_text(encoding="utf-8")

    match = re.search(r"^PARAMETER num_ctx (\d+)$", modelfile, re.MULTILINE)
    assert match is not None, f"{stem}.Modelfile sets no num_ctx"
    assert int(match.group(1)) >= MIN_CONTEXT
