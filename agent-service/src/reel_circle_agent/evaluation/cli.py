"""`uv run reel-eval`: replays the scenarios, prints the agent scorecard, fails below a threshold.

`--langsmith` also uploads the scenarios as a LangSmith dataset and runs an experiment over it.
"""

import argparse
import os
from pathlib import Path

from .runner import SCENARIOS_DIR, load_scenarios, run_scenarios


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
    args = parser.parse_args(argv)
    scenarios = load_scenarios(args.scenarios)
    scorecard = run_scenarios(scenarios)
    print(scorecard.render())
    if args.langsmith:
        if not os.environ.get("LANGSMITH_API_KEY"):
            print("--langsmith needs LANGSMITH_API_KEY")
            return 2
        from langsmith import Client

        from .langsmith_experiment import run_experiment

        results = run_experiment(Client(), scenarios)
        print(f"LangSmith experiment: {results.experiment_name}")
    return 0 if scorecard.scenario_pass_rate >= args.min_scenario_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
