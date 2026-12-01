"""`uv run reel-grounding build | label | judge` (see grounding.py).

The judge model is configured apart from the agent's: JUDGE_MODEL as `<provider>:<model>` for
LangChain's init_chat_model (for example `openai:openai/gpt-oss-120b`), with optional JUDGE_BASE_URL
for an OpenAI-compatible server (for example Groq) and JUDGE_API_KEY (else the provider's usual key).
"""

import argparse
import asyncio
import os
from typing import Any

from .grounding import (
    CASES_FILE,
    LABELS_FILE,
    agent_explanations,
    build_cases,
    label_cases,
    read_json,
    run_judge,
    write_json,
)


def judge_model() -> Any:
    """The judge chat model from JUDGE_*, or None when JUDGE_MODEL is not set."""
    spec = os.environ.get("JUDGE_MODEL")
    if not spec:
        return None
    from langchain.chat_models import init_chat_model

    provider, _, model = spec.partition(":") if ":" in spec else ("openai", "", spec)
    options: dict[str, Any] = {"temperature": 0, "max_retries": 2}
    if os.environ.get("JUDGE_BASE_URL"):
        options["base_url"] = os.environ["JUDGE_BASE_URL"]
    if os.environ.get("JUDGE_API_KEY"):
        options["api_key"] = os.environ["JUDGE_API_KEY"]
    return init_chat_model(model, model_provider=provider, **options)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="reel-grounding", description="Grounded-explanation judge.")
    parser.add_argument("command", choices=["build", "label", "judge"])
    args = parser.parse_args(argv)
    if args.command == "build":
        cases = build_cases(agent_explanations())
        write_json(CASES_FILE, cases)
        print(f"Wrote {len(cases)} cases to {CASES_FILE}")
        return 0
    cases = read_json(CASES_FILE, [])
    labels = read_json(LABELS_FILE, {})
    if args.command == "label":
        label_cases(cases, labels, save=lambda done: write_json(LABELS_FILE, done))
        print(f"{len(labels)}/{len(cases)} cases labelled ({LABELS_FILE})")
        return 0
    model = judge_model()
    if model is None:
        print("The judge needs JUDGE_MODEL (and JUDGE_BASE_URL / JUDGE_API_KEY for an OpenAI-compatible server)")
        return 2
    print(asyncio.run(run_judge(model, cases, labels)).render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
