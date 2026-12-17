"""Run the golden cases on a real model and write a report: `uv run python -m evals.run`.

    uv run python -m evals.run --list                                  # which cases would run; no model
    uv run python -m evals.run --profile ollama:gemma4:26b --repeat 3
    uv run python -m evals.run --profile anthropic:haiku --tags dates,multi_turn
    uv run python -m evals.run --profile ollama:qwen3:4b --cases tomorrow_english --repeat 1

Each profile runs the selected cases `--repeat` times over the frozen world (no weather API is called), one
run at a time: local models share 24 GB of RAM, and timings are only comparable when nothing else runs.
A case passes a trial when every code grader passes; it passes pass^k only when all k trials pass. A trial
that raised (a crash, not a wrong answer) counts as failed.

The report is printed as a table and written as JSON to `evals/reports/` (git-ignored), one file per
profile, so runs on different models and days can be compared later.
"""

import argparse
import asyncio
import json
import os
import statistics
import subprocess
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_evals import Dataset
from pydantic_evals.reporting import EvaluationReport

from evals.cases import CaseSpec, EvalInput
from evals.golden import GOLDEN
from evals.harness import build_dataset, make_task
from weather_agent.agent import AgentResult, build_agent
from weather_agent.model import PROFILES, build_model, get_profile

REPORTS_DIR = Path(__file__).parent / "reports"
GRADERS = ("kind", "tools", "dates", "grounded", "content", "language")
METRICS = ("requests", "tool_calls", "retries", "input_tokens", "output_tokens", "truncated")

type Task = Callable[[EvalInput], Awaitable[AgentResult]]


@dataclass
class CaseSummary:
    name: str
    tags: list[str]
    trials: int
    passed: int  # trials where every grader passed
    errors: list[str]  # trials that raised, with the error message
    grader_failures: dict[str, list[str]]  # grader -> the reason of each trial it failed
    seconds: list[float]
    metrics: dict[str, float]  # mean per trial, over trials that finished
    truncated: int = 0  # trials where a model response stopped at max_tokens
    # What each finished trial did, so a failure can be read without running it again.
    replies: list[dict[str, Any]] = field(default_factory=list)

    @property
    def pass_k(self) -> bool:
        return self.trials > 0 and self.passed == self.trials


@dataclass
class ProfileSummary:
    profile: str
    repeat: int
    started_at: str
    seconds: float
    commit: str
    cases: list[CaseSummary] = field(default_factory=list)

    def totals(self) -> dict[str, Any]:
        trials = sum(case.trials for case in self.cases)
        passed = sum(case.passed for case in self.cases)
        durations = [second for case in self.cases for second in case.seconds]
        graded = trials - sum(len(case.errors) for case in self.cases)
        return {
            "cases": len(self.cases),
            "pass_k": sum(case.pass_k for case in self.cases),
            "trials": trials,
            "trials_passed": passed,
            "pass_rate": round(passed / trials, 3) if trials else 0.0,
            "errors": sum(len(case.errors) for case in self.cases),
            "truncated": sum(case.truncated for case in self.cases),
            # Over the trials that finished and were graded; a crashed trial has no verdicts.
            "grader_pass_rate": {
                grader: round(1 - sum(len(case.grader_failures.get(grader, [])) for case in self.cases) / graded, 3)
                if graded
                else None
                for grader in GRADERS
            },
            "median_seconds": round(statistics.median(durations), 1) if durations else None,
        }

    def to_json(self) -> dict[str, Any]:
        cases = [asdict(case) | {"pass_k": case.pass_k} for case in self.cases]
        return {
            "profile": self.profile,
            "repeat": self.repeat,
            "started_at": self.started_at,
            "seconds": self.seconds,
            "commit": self.commit,
            "totals": self.totals(),
            "cases": cases,
        }


def select_cases(names: Sequence[str] = (), tags: Sequence[str] = ()) -> Dataset[EvalInput, AgentResult, CaseSpec]:
    """The golden dataset cut down to the named cases and to cases with any of the tags; none means all."""
    unknown = sorted(set(names) - set(GOLDEN))
    if unknown:
        raise ValueError(f"Unknown case(s): {', '.join(unknown)}")
    full = build_dataset()
    cases = [
        case
        for case in full.cases
        if (not names or case.name in names)
        and (not tags or (case.metadata is not None and case.metadata.tags & set(tags)))
    ]
    if not cases:
        raise ValueError("No golden case matches the --cases and --tags given")
    return Dataset(name=full.name, cases=cases, evaluators=full.evaluators)


async def evaluate(
    dataset: Dataset[EvalInput, AgentResult, CaseSpec], task: Task, *, repeat: int, name: str, progress: bool = True
) -> EvaluationReport[EvalInput, AgentResult, CaseSpec]:
    return await dataset.evaluate(task, name=name, repeat=repeat, max_concurrency=1, progress=progress)


def tool_calls(result: AgentResult) -> list[str]:
    """Each tool call of the run as `name(arguments)`, in order."""
    return [
        f"{part.tool_name}({part.args_as_json_str()})"
        for message in result.messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]


def summarize(
    report: EvaluationReport[EvalInput, AgentResult, CaseSpec],
    dataset: Dataset[EvalInput, AgentResult, CaseSpec],
    *,
    profile: str,
    repeat: int,
    started_at: datetime,
    seconds: float,
    commit: str = "",
) -> ProfileSummary:
    """Group the report's trials by golden case."""
    summaries = {
        case.name: CaseSummary(
            name=case.name or "",
            tags=sorted(case.metadata.tags) if case.metadata else [],
            trials=0,
            passed=0,
            errors=[],
            grader_failures={},
            seconds=[],
            metrics={},
        )
        for case in dataset.cases
    }
    metric_values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for trial in report.cases:
        summary = summaries[trial.source_case_name or trial.name]
        summary.trials += 1
        summary.seconds.append(round(trial.task_duration, 2))
        failed = {name: result for name, result in trial.assertions.items() if not result.value}
        for name, result in failed.items():
            summary.grader_failures.setdefault(name, []).append(result.reason or "")
        # A grader that crashed is a broken eval, not a model failure: report it as an error, not as graded.
        crashed = "; ".join(
            f"evaluator {failure.name}: {failure.error_message}" for failure in trial.evaluator_failures
        )
        if crashed:
            summary.errors.append(crashed)
        passed = not failed and not crashed
        if passed:
            summary.passed += 1
        summary.replies.append(
            {
                "passed": passed,
                "kind": trial.output.reply.kind,
                "text": trial.output.reply.text,
                "tool_calls": tool_calls(trial.output),
                "failure": trial.output.failure,  # why the run gave up, when the reply is the stock error
            }
        )
        for name, score in trial.scores.items():
            metric_values[summary.name][name].append(float(score.value))
        if "truncated" in trial.scores and float(trial.scores["truncated"].value) > 0:
            summary.truncated += 1
    for failure in report.failures:
        summary = summaries[failure.source_case_name or failure.name]
        summary.trials += 1
        summary.errors.append(failure.error_message)
    for name, values in metric_values.items():
        summaries[name].metrics = {metric: round(statistics.fmean(found), 1) for metric, found in values.items()}
    return ProfileSummary(
        profile=profile,
        repeat=repeat,
        started_at=started_at.isoformat(timespec="seconds"),
        seconds=round(seconds, 1),
        commit=commit,
        cases=list(summaries.values()),
    )


def render(summary: ProfileSummary) -> str:
    """A plain-text table: one row per case, then the totals."""
    width = max(len(case.name) for case in summary.cases)
    lines = [f"{summary.profile} · k={summary.repeat} · {summary.seconds:.0f} s", ""]
    lines.append(f"{'case':<{width}}  pass^k  trials  median s  failed graders / errors")
    for case in summary.cases:
        problems = [f"{grader} x{len(reasons)}" for grader, reasons in sorted(case.grader_failures.items())]
        problems += [f"error x{len(case.errors)}"] if case.errors else []
        median = f"{statistics.median(case.seconds):.1f}" if case.seconds else "-"
        lines.append(
            f"{case.name:<{width}}  {'yes' if case.pass_k else 'NO':<6}  {case.passed}/{case.trials:<4}  "
            f"{median:>8}  {', '.join(problems)}"
        )
    totals = summary.totals()
    graders = ", ".join(
        f"{grader} {'-' if rate is None else f'{rate:.0%}'}" for grader, rate in totals["grader_pass_rate"].items()
    )
    median = "-" if totals["median_seconds"] is None else f"{totals['median_seconds']} s"
    errors = sorted({error for case in summary.cases for error in case.errors})
    lines += [
        "",
        f"pass^k: {totals['pass_k']}/{totals['cases']} cases · trials passed: {totals['trials_passed']}/"
        f"{totals['trials']} ({totals['pass_rate']:.0%}) · errors: {totals['errors']} · "
        f"trials with a truncated reply: {totals['truncated']}",
        f"graders (of graded trials): {graders} · median run: {median}",
    ]
    lines += [f"error: {error[:200]}" for error in errors[:3]]
    for case in summary.cases:
        for reply in case.replies:
            if not reply["passed"]:
                lines.append(f"failed {case.name}: [{reply['kind']}] {reply['text'][:200]}")
                if reply["failure"]:
                    lines.append(f"  gave up: {reply['failure'][:200]}")
    return "\n".join(lines)


def write_report(summary: ProfileSummary, directory: Path = REPORTS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = summary.started_at.replace(":", "").replace("-", "")[:15]
    path = directory / f"{stamp}_{summary.profile.replace(':', '_').replace('+', '_')}.json"
    path.write_text(json.dumps(summary.to_json(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def current_commit() -> str:
    try:
        found = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return found.stdout.strip()


async def run_profile(
    profile_name: str,
    dataset: Dataset[EvalInput, AgentResult, CaseSpec],
    *,
    repeat: int,
    task: Task | None = None,
    progress: bool = True,
) -> ProfileSummary:
    """Run the dataset on one profile. Tests pass a `task` with a scripted model instead of the real one."""
    if task is None:
        profile = get_profile(profile_name)
        task = make_task(build_agent(build_model(profile), profile))
    started_at = datetime.now(UTC)
    report = await evaluate(dataset, task, repeat=repeat, name=profile_name, progress=progress)
    seconds = (datetime.now(UTC) - started_at).total_seconds()
    return summarize(
        report,
        dataset,
        profile=profile_name,
        repeat=repeat,
        started_at=started_at,
        seconds=seconds,
        commit=current_commit(),
    )


def _csv(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evals.run", description="Run the golden cases on a model.")
    parser.add_argument(
        "--profile",
        action="append",
        choices=list(PROFILES),
        help="model profile; repeat the flag for several (default: WEATHER_MODEL or the default profile)",
    )
    parser.add_argument("--repeat", type=int, default=3, help="trials per case, for pass^k (default: 3)")
    parser.add_argument("--tags", type=_csv, default=[], help="only cases with any of these tags, comma-separated")
    parser.add_argument("--cases", type=_csv, default=[], help="only these cases, comma-separated")
    parser.add_argument("--out", type=Path, default=REPORTS_DIR, help="where the JSON reports go")
    parser.add_argument("--list", action="store_true", help="print the selected cases and stop; runs no model")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    try:
        dataset = select_cases(args.cases, args.tags)
        profiles = args.profile or [get_profile().name]  # a bad WEATHER_MODEL is a usage error too
    except ValueError as error:
        parser.error(str(error))
    if args.list:
        for case in dataset.cases:
            tags = ", ".join(sorted(case.metadata.tags)) if case.metadata else ""
            print(f"{case.name}  [{tags}]")
        print(f"\n{len(dataset.cases)} cases, {args.repeat} trials each, on: {', '.join(profiles)}")
        return 0
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    for name in profiles:
        summary = asyncio.run(run_profile(name, dataset, repeat=args.repeat))
        path = write_report(summary, args.out)
        print(render(summary))
        print(f"report: {path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
