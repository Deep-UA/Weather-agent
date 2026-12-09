"""The `weather-agent` command line: arguments that are wrong are refused before any model runs."""

import pytest

from weather_agent.cli import main

pytestmark = pytest.mark.unit


def test_a_mistyped_timezone_is_an_error_not_a_silent_utc(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--tz", "America/NewYork", "weather tomorrow in Tokyo"])

    assert exit_info.value.code == 2
    assert "unknown timezone 'America/NewYork'" in capsys.readouterr().err
