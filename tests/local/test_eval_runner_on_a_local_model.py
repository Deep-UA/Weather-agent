"""One golden case on a real local model, end to end through the eval runner. By hand only, with Ollama
running and the `weather-*` tags built (see ollama/README.md):

    WEATHER_MODEL=ollama:gemma4:26b uv run pytest -m local

It checks the wiring (model, agent, frozen world, graders, report), not the model's quality: that is what
`python -m evals.run` is for.
"""

from pathlib import Path

import pytest

from evals.run import run_profile, select_cases, write_report
from weather_agent.model import get_profile

pytestmark = [pytest.mark.local, pytest.mark.anyio]


async def test_one_case_runs_end_to_end_on_the_configured_model(tmp_path: Path) -> None:
    profile = get_profile()
    if profile.provider != "ollama":
        pytest.skip(f"{profile.name} is not a local profile; set WEATHER_MODEL to an ollama:* profile")

    summary = await run_profile(profile.name, select_cases(["tomorrow_english"]), repeat=1, progress=False)

    (case,) = summary.cases
    assert case.trials == 1
    assert case.errors == []  # the model answered something the graders could read
    assert write_report(summary, tmp_path).exists()
