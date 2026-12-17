"""The eval runner, driven by scripted agents: selection, grouping trials into pass^k, the report files."""

import json
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, TextPart

from evals import graders
from evals.cases import EvalInput
from evals.golden import GOLDEN
from evals.graders import run_metrics
from evals.run import ProfileSummary, Task, main, render, run_profile, select_cases, write_report
from tests.unit.evals.scripted import ORACLE, Variation, run_scripted
from weather_agent.agent import AgentResult, Reply

pytestmark = [pytest.mark.unit, pytest.mark.anyio]

SPEC_BY_INPUTS = {inputs: spec for inputs, spec in GOLDEN.values()}


def scripted(variation: Variation = ORACLE, *, crash_on: str | None = None) -> Task:
    async def task(inputs: EvalInput) -> AgentResult:
        if crash_on is not None and inputs == GOLDEN[crash_on][0]:
            raise RuntimeError("model server went away")
        return await run_scripted(inputs, SPEC_BY_INPUTS[inputs], variation)

    return task


async def run(
    cases: list[str], variation: Variation = ORACLE, *, repeat: int = 2, crash_on: str | None = None
) -> ProfileSummary:
    task = scripted(variation, crash_on=crash_on)
    return await run_profile("scripted", select_cases(cases), repeat=repeat, task=task, progress=False)


def test_cases_are_selected_by_name_and_by_tag() -> None:
    assert [case.name for case in select_cases(["today", "off_topic"]).cases] == ["today", "off_topic"]
    by_tag = {case.name for case in select_cases(tags=["multi_turn"]).cases}
    assert by_tag == {name for name, (_, spec) in GOLDEN.items() if "multi_turn" in spec.tags}
    assert len(select_cases().cases) == len(GOLDEN)


def test_an_unknown_case_or_an_empty_selection_is_an_error() -> None:
    with pytest.raises(ValueError, match="Unknown case"):
        select_cases(["no_such_case"])
    with pytest.raises(ValueError, match="No golden case"):
        select_cases(["today"], tags=["multi_turn"])


async def test_a_correct_agent_passes_pass_k_on_every_case() -> None:
    summary = await run(["today", "ambiguous_place", "follow_up_day_after"], repeat=3)

    totals = summary.totals()
    assert [(case.name, case.trials, case.passed, case.pass_k) for case in summary.cases] == [
        ("today", 3, 3, True),
        ("ambiguous_place", 3, 3, True),
        ("follow_up_day_after", 3, 3, True),
    ]
    assert totals["pass_k"] == 3
    assert totals["pass_rate"] == 1.0
    assert totals["grader_pass_rate"] == {
        "kind": 1.0,
        "tools": 1.0,
        "dates": 1.0,
        "grounded": 1.0,
        "content": 1.0,
        "language": 1.0,
    }
    assert summary.cases[0].metrics["requests"] == 3


async def test_a_failing_grader_is_named_with_its_reason() -> None:
    summary = await run(["today", "off_topic"], Variation(shift_days=1))

    today, off_topic = summary.cases
    assert not today.pass_k
    assert today.passed == 0
    assert list(today.grader_failures) == ["dates"]
    assert all("asked for" in reason for reason in today.grader_failures["dates"])
    assert off_topic.pass_k  # no dates to get wrong
    assert summary.totals()["grader_pass_rate"]["dates"] == 0.5


async def test_a_trial_that_crashes_counts_as_a_failed_trial() -> None:
    summary = await run(["today", "off_topic"], crash_on="today")

    today, off_topic = summary.cases
    assert (today.trials, today.passed, today.pass_k) == (2, 0, False)
    assert today.errors == ["RuntimeError: model server went away"] * 2
    assert off_topic.pass_k
    assert summary.totals()["errors"] == 2
    # Grader rates are over graded trials, so a crash doesn't pass for a grader verdict either way.
    assert summary.totals()["grader_pass_rate"]["kind"] == 1.0
    assert "error: RuntimeError: model server went away" in render(summary)


async def test_the_report_is_written_as_json_and_printed_as_a_table(tmp_path: Path) -> None:
    summary = await run(["today", "off_topic"], Variation(shift_days=1))
    summary.profile = "ollama:granite4.2:8b+thinking"

    path = write_report(summary, tmp_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    table = render(summary)

    assert path.parent == tmp_path
    assert ":" not in path.name
    assert "+" not in path.name
    assert saved["profile"] == "ollama:granite4.2:8b+thinking"
    assert saved["totals"]["pass_k"] == 1
    assert [(case["name"], case["pass_k"]) for case in saved["cases"]] == [("today", False), ("off_topic", True)]
    assert "dates x2" in table
    # The failed trials' replies and tool calls are kept, so a failure can be read without a rerun.
    reply = saved["cases"][0]["replies"][0]
    assert reply["passed"] is False
    assert reply["kind"] == "answer"
    assert reply["tool_calls"][0].startswith("geo_search_location(")
    assert f"failed today: [answer] {reply['text']}" in table
    assert "pass^k: 1/2 cases" in table


def test_a_response_cut_off_at_max_tokens_is_counted() -> None:
    cut = ModelResponse(parts=[TextPart("Let me think about")], finish_reason="length")
    result = AgentResult(reply=Reply(kind="error", text="..."), messages=[cut])

    assert run_metrics(result)["truncated"] == 1


def test_list_prints_the_selection_without_running_a_model(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--list", "--tags", "multi_turn", "--profile", "anthropic:haiku"]) == 0

    printed = capsys.readouterr().out
    assert "follow_up_day_after" in printed
    assert "today" not in printed
    assert "anthropic:haiku" in printed


@pytest.mark.parametrize(
    "argv",
    [["--cases", "no_such_case"], ["--repeat", "0"], ["--profile", "ollama:no-such-model"]],
    ids=["unknown-case", "no-trials", "unknown-profile"],
)
def test_bad_arguments_stop_before_any_run(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main([*argv, "--list"])
    assert stopped.value.code == 2


async def test_a_single_trial_per_case_is_grouped_by_the_case_name() -> None:
    summary = await run(["today", "off_topic"], repeat=1)

    assert [(case.name, case.trials, case.pass_k) for case in summary.cases] == [
        ("today", 1, True),
        ("off_topic", 1, True),
    ]


async def test_a_grader_that_crashes_is_reported_as_an_error_not_a_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object) -> graders.Verdict:
        raise KeyError("latitude")

    monkeypatch.setattr(graders, "grade_tools", broken)

    summary = await run(["today"], repeat=1)

    (today,) = summary.cases
    assert not today.pass_k
    assert len(today.errors) == 1
    assert "latitude" in today.errors[0]
    assert summary.totals()["grader_pass_rate"]["kind"] is None  # no trial was graded


def test_a_bad_default_profile_is_a_usage_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEATHER_MODEL", "bogus")

    with pytest.raises(SystemExit) as stopped:
        main(["--list"])
    assert stopped.value.code == 2
