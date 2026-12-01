"""The scenarios as a LangSmith dataset, scored by LangSmith experiments with the same evaluators.

`uv run reel-eval --langsmith` uploads the scenarios (one example per scenario, matched by scenario id,
so running it again updates instead of duplicating) and runs an experiment named after the git
commit. Each example replays its scenario through the same runner as the local scorecard, so the
experiment's scores are the scorecard's: a scenario score, a score per evaluator (the share of turns
it passed) and, as summary scores, the gating scenario pass rate and, with repetitions, pass@k and
pass^k. Needs LANGSMITH_API_KEY (and optionally LANGSMITH_ENDPOINT, LANGSMITH_WORKSPACE_ID).
"""

import os
import subprocess
from collections.abc import Callable
from typing import Any

from .runner import REPO_ROOT, Outcome, Scenario, scenario_runner

DATASET_NAME = "reel-circle-agent-scenarios"
_DATASET_DESCRIPTION = "Scripted Reel Circle conversations (agent-service/evals/scenarios), one example each."


def current_commit() -> str:
    """The short git commit experiments are named after (GITHUB_SHA in CI, `local` without git)."""
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"][:7]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "local"


def sync_dataset(client: Any, scenarios: list[Scenario], name: str = DATASET_NAME) -> Any:
    """Creates the dataset if needed and makes its examples match the scenarios, by scenario id:
    new scenarios are added, changed ones updated, removed ones deleted."""
    if client.has_dataset(dataset_name=name):
        dataset = client.read_dataset(dataset_name=name)
    else:
        dataset = client.create_dataset(name, description=_DATASET_DESCRIPTION)
    existing = {
        (example.metadata or {}).get("scenario_id"): example for example in client.list_examples(dataset_id=dataset.id)
    }
    for scenario in scenarios:
        inputs, metadata = {"scenario": scenario.raw}, {"scenario_id": scenario.id}
        example = existing.pop(scenario.id, None)
        if example is None:
            client.create_example(inputs=inputs, metadata=metadata, dataset_id=dataset.id)
        elif example.inputs != inputs:
            client.update_example(example.id, inputs=inputs, metadata=metadata)
    for example in existing.values():
        client.delete_example(example.id)
    return dataset


def outcome_outputs(outcome: Outcome) -> dict[str, Any]:
    """What an experiment run records for one scenario."""
    run = outcome.run
    return {
        "scenario_id": outcome.scenario.id,
        "injected": bool(outcome.scenario.inject),
        "status": outcome.status,
        "passed": run.passed,
        "scores": run.passes,
        "failures": [f"turn {f.turn} [{f.evaluator}]: {f.reason}" for f in run.failures],
    }


def scenario_scores(outputs: dict[str, Any]) -> dict[str, Any]:
    """Row evaluator: the scenario passed or not, and each evaluator's share of passed turns."""
    results = [{"key": "scenario_passed", "score": int(outputs["passed"])}]
    results += [{"key": name, "score": passed / applied} for name, (passed, applied) in outputs["scores"].items()]
    return {"results": results}


def summary_scores(outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """Summary evaluator: the scorecard's gating pass rate (known issues left out) and, when each
    scenario ran more than once, pass@k (at least one run passed) and pass^k (every run passed) over
    the scenarios without injected failures, as in the reliability report."""
    gating = [output["passed"] for output in outputs if output["status"] == "gating"]
    results = [{"key": "scenario_pass_rate", "score": sum(gating) / len(gating) if gating else 0.0}]
    runs: dict[str, list[bool]] = {}
    for output in outputs:
        if not output.get("injected"):
            runs.setdefault(output["scenario_id"], []).append(output["passed"])
    if runs and max(len(passes) for passes in runs.values()) > 1:
        results += [
            {"key": "pass@k", "score": sum(any(p) for p in runs.values()) / len(runs)},
            {"key": "pass^k", "score": sum(all(p) for p in runs.values()) / len(runs)},
        ]
    return {"results": results}


def run_experiment(
    client: Any,
    scenarios: list[Scenario],
    model: Any = None,
    repetitions: int = 1,
    evaluate: Callable[..., Any] | None = None,
    record: Callable[[Outcome], None] | None = None,
) -> Any:
    """Syncs the dataset, then runs one experiment over it (sequentially: the runner is not concurrent).
    `record` sees every scenario outcome too (the reliability report uses it)."""
    if evaluate is None:
        from langsmith import evaluate
    dataset = sync_dataset(client, scenarios)
    commit = current_commit()
    with scenario_runner(model) as play:

        def target(inputs: dict[str, Any]) -> dict[str, Any]:
            outcome = play(Scenario.from_dict(inputs["scenario"]))
            if record:
                record(outcome)
            return outcome_outputs(outcome)

        return evaluate(
            target,
            data=dataset.name,
            evaluators=[scenario_scores],
            summary_evaluators=[summary_scores],
            experiment_prefix=f"reel-eval-{commit}",
            metadata={
                "commit": commit,
                "model": "rules" if model is None else getattr(model, "model_name", "configured"),
                "repetitions": repetitions,
            },
            num_repetitions=repetitions,
            max_concurrency=0,
            client=client,
        )
