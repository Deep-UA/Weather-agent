"""The Pydantic Evals wiring, exercised with scripted agents instead of a model."""

from collections.abc import Awaitable, Callable

import pytest
from pydantic_evals.reporting import EvaluationReport

from evals.cases import CaseSpec, EvalInput
from evals.golden import GOLDEN
from evals.harness import CodeGraders, build_dataset
from tests.unit.evals.scripted import ORACLE, Variation, run_scripted
from weather_agent.agent import AgentResult

pytestmark = [pytest.mark.unit, pytest.mark.anyio]

SPEC_BY_INPUTS: dict[EvalInput, CaseSpec] = {inputs: spec for inputs, spec in GOLDEN.values()}


def scripted_task(variation: Variation = ORACLE) -> Callable[[EvalInput], Awaitable[AgentResult]]:
    async def run(inputs: EvalInput) -> AgentResult:
        return await run_scripted(inputs, SPEC_BY_INPUTS[inputs], variation)

    return run


def failed_assertions(report: EvaluationReport[EvalInput, AgentResult, CaseSpec]) -> set[tuple[str, str]]:
    return {
        (case.source_case_name or case.name, name)
        for case in report.cases
        for name, result in case.assertions.items()
        if not result.value
    }


async def test_a_correct_agent_passes_every_check_on_every_case() -> None:
    report = await build_dataset().evaluate(scripted_task(), progress=False)

    assert len(report.cases) == len(GOLDEN)
    assert report.failures == []
    assert failed_assertions(report) == set()
    assert {name for case in report.cases for name in case.assertions} == {
        "kind",
        "tools",
        "dates",
        "grounded",
        "content",
        "language",
    }


async def test_each_case_is_run_k_times_for_pass_k() -> None:
    report = await build_dataset().evaluate(scripted_task(), progress=False, repeat=3)

    assert len(report.cases) == 3 * len(GOLDEN)
    assert failed_assertions(report) == set()


async def test_the_report_names_the_check_that_failed_and_says_why() -> None:
    # Every run asks for dates one day late; only the cases that have a date expectation can notice.
    report = await build_dataset().evaluate(scripted_task(Variation(shift_days=1)), progress=False)

    # `next_three_days` accepts two ranges, one day apart, so a day's shift is still correct there.
    dated = {name for name, (_, spec) in GOLDEN.items() if len(spec.date_offsets) == 1}
    assert {case for case, check in failed_assertions(report) if check == "dates"} == dated
    reasons = {
        result.reason
        for case in report.cases
        for name, result in case.assertions.items()
        if name == "dates" and not result.value
    }
    assert all(reason and "asked for" in reason for reason in reasons)


async def test_run_cost_is_reported_as_scores() -> None:
    report = await build_dataset().evaluate(scripted_task(), progress=False)

    case = next(case for case in report.cases if case.name == "tomorrow_english")
    assert case.scores["requests"].value == 3
    assert {"tool_calls", "retries", "input_tokens", "output_tokens"} <= set(case.scores)


def test_the_dataset_carries_the_code_graders() -> None:
    dataset = build_dataset()

    assert [type(evaluator) for evaluator in dataset.evaluators] == [CodeGraders]
    assert [case.name for case in dataset.cases] == list(GOLDEN)
