"""`uv run reel-eval`: replays the scenarios, prints the agent scorecard, fails below a threshold.

`--langsmith` also uploads the scenarios as a LangSmith dataset and runs an experiment over it.
`--reliability --k 5` instead plays every scenario without injected failures k times with the
configured chat model and reports pass@k, pass^k and the run cost (with `--langsmith`, in one
experiment with k repetitions). Without a configured model it prints that it skipped and succeeds.
"""

import argparse
import os
from pathlib import Path

from .runner import SCENARIOS_DIR, load_scenarios, run_scenarios


def _langsmith_client():
    from langsmith import Client

    return Client()


def _reliability(args: argparse.Namespace, scenarios: list) -> int:
    from langchain_core.callbacks import UsageMetadataCallbackHandler

    from ..model_extraction import configured_chat_model
    from .reliability import CountingModel, Reliability, run_reliability

    model = configured_chat_model()
    if model is None:
        print("Reliability skipped: no chat model configured (AGENT_MODEL or OPENAI_API_KEY)")
        return 0
    if isinstance(getattr(model, "reason", None), Exception):  # a configuration that could not be built
        print(f"Reliability needs a working chat model: {model.reason}")
        return 2
    if not args.langsmith:
        print(run_reliability(scenarios, model, args.k).render())
        return 0
    from .langsmith_experiment import run_experiment

    usage, report = UsageMetadataCallbackHandler(), Reliability(k=args.k)
    results = run_experiment(
        _langsmith_client(),
        scenarios,
        model=CountingModel(model, usage),
        repetitions=args.k,
        record=lambda outcome: None if outcome.scenario.inject else report.add(outcome),
    )
    report.usage = usage.usage_metadata
    print(report.render())
    print(f"LangSmith experiment: {results.experiment_name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="reel-eval", description="Score the recommendation agent on scenarios.")
    parser.add_argument("--scenarios", type=Path, default=SCENARIOS_DIR, help="folder of scenario JSON files")
    parser.add_argument(
        "--min-scenario-pass", type=float, default=1.0, help="exit with an error below this share of passed scenarios"
    )
    parser.add_argument(
        "--langsmith",
        action="store_true",
        help="also sync the LangSmith dataset and run an experiment (LANGSMITH_API_KEY)",
    )
    parser.add_argument(
        "--reliability", action="store_true", help="play each scenario k times with the configured chat model"
    )
    parser.add_argument("--k", type=int, default=5, help="runs per scenario for --reliability (default 5)")
    args = parser.parse_args(argv)
    if args.langsmith and not os.environ.get("LANGSMITH_API_KEY"):
        print("--langsmith needs LANGSMITH_API_KEY")
        return 2
    scenarios = load_scenarios(args.scenarios)
    if args.reliability:
        return _reliability(args, scenarios)
    scorecard = run_scenarios(scenarios)
    print(scorecard.render())
    if args.langsmith:
        from .langsmith_experiment import run_experiment

        results = run_experiment(_langsmith_client(), scenarios)
        print(f"LangSmith experiment: {results.experiment_name}")
    return 0 if scorecard.scenario_pass_rate >= args.min_scenario_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
