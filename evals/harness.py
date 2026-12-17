"""Pydantic Evals wiring: the task that runs one case, the code-grader evaluator and the dataset."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from pydantic_ai import Agent
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import EvaluationReason, Evaluator, EvaluatorContext, EvaluatorOutput

from evals import graders
from evals.cases import CaseSpec, EvalInput
from evals.golden import GOLDEN
from evals.world import NOW, WorldProvider
from weather_agent.agent import AgentDeps, AgentResult, Reply, ask, pick_language, translation_target
from weather_core.dates import resolve_timezone
from weather_core.errors import RateLimitedError


def deps_for(inputs: EvalInput) -> AgentDeps:
    """The deps the service would build, with a translator: a Ukrainian or Polish question gets an English run."""
    error = (
        RateLimitedError("Open-Meteo is rate limiting requests.") if inputs.forecast_error == "rate_limited" else None
    )
    language = pick_language(inputs.question)
    return AgentDeps(
        provider=WorldProvider(forecast_error=error),
        now=NOW,
        timezone=resolve_timezone(inputs.timezone),
        reply_in_english=translation_target(inputs.question, None, language) is not None,
        language=language,
    )


def make_task(agent: Agent[AgentDeps, Reply]) -> Callable[[EvalInput], Awaitable[AgentResult]]:
    async def run_case(inputs: EvalInput) -> AgentResult:
        return await ask(agent, inputs.question, deps_for(inputs), history=inputs.history)

    return run_case


@dataclass
class CodeGraders(Evaluator[EvalInput, AgentResult, CaseSpec]):
    """Six pass/fail checks and the cost of the run as scores."""

    def evaluate(self, ctx: EvaluatorContext[EvalInput, AgentResult, CaseSpec]) -> EvaluatorOutput:
        spec = ctx.metadata
        if spec is None:
            raise ValueError(f"case {ctx.name!r} has no CaseSpec")
        verdicts = {
            "kind": graders.grade_kind(ctx.output, spec),
            "tools": graders.grade_tools(ctx.output, spec),
            "dates": graders.grade_dates(ctx.output, ctx.inputs, spec),
            "grounded": graders.grade_grounding(ctx.output, ctx.inputs),
            "content": graders.grade_content(ctx.output, spec),
            "language": graders.grade_language(ctx.output, ctx.inputs),
        }
        output: dict[str, bool | int | EvaluationReason] = {
            name: EvaluationReason(verdict.passed, verdict.reason or None) for name, verdict in verdicts.items()
        }
        output |= graders.run_metrics(ctx.output)
        return output


def build_dataset() -> Dataset[EvalInput, AgentResult, CaseSpec]:
    cases = [Case(name=name, inputs=inputs, metadata=spec) for name, (inputs, spec) in GOLDEN.items()]
    return Dataset(name="weather-golden-v0", cases=cases, evaluators=[CodeGraders()])
