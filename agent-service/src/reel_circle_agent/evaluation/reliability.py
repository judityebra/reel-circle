"""Repeated runs with the real chat model: pass@k and pass^k per scenario and overall, and what it cost.

`uv run reel-eval --reliability --k 5` plays every scenario without injected failures k times with
the configured chat model (AGENT_MODEL or OPENAI_API_KEY) in place of rules and scripts. pass@k is
the share of scenarios that passed at least once, pass^k the share that passed every time: an agent
users can rely on needs a high pass^k, not just pass@k. Token use is counted on every model call and
priced from the table below.
"""

import os
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import UsageMetadataCallbackHandler

from .runner import Outcome, Scenario, scenario_runner

#: US dollars per million (input, output) tokens, matched by model-name prefix (OpenAI list prices).
PRICES_PER_MILLION = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
}


class CountingModel:
    """The configured chat model, with every structured-output call reporting its token use."""

    def __init__(self, model: Any, usage: UsageMetadataCallbackHandler):
        self._model = model
        self.usage = usage

    def with_structured_output(self, *args: Any, **kwargs: Any) -> Any:
        structured = self._model.with_structured_output(*args, **kwargs)
        return structured.with_config(callbacks=[self.usage]) if hasattr(structured, "with_config") else structured

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


def _price(model_name: str) -> tuple[float, float] | None:
    """REEL_EVAL_PRICE_PER_MILLION="<input>,<output>" prices any model (another provider, a new model)."""
    if override := os.environ.get("REEL_EVAL_PRICE_PER_MILLION"):
        price_in, _, price_out = override.partition(",")
        return float(price_in), float(price_out)
    matches = [prefix for prefix in PRICES_PER_MILLION if model_name.startswith(prefix)]
    return PRICES_PER_MILLION[max(matches, key=len)] if matches else None


def run_cost(usage: dict[str, dict[str, Any]]) -> tuple[float | None, int, int]:
    """(dollars or None when a model has no price, input tokens, output tokens) for a usage record."""
    dollars: float | None = 0.0
    tokens_in = tokens_out = 0
    for model_name, record in usage.items():
        used_in, used_out = record.get("input_tokens", 0), record.get("output_tokens", 0)
        tokens_in, tokens_out = tokens_in + used_in, tokens_out + used_out
        price = _price(model_name)
        if price is None or dollars is None:
            dollars = None
        else:
            dollars += (used_in * price[0] + used_out * price[1]) / 1_000_000
    return dollars, tokens_in, tokens_out


@dataclass
class Reliability:
    k: int
    #: scenario id -> whether each run passed
    runs: dict[str, list[bool]] = field(default_factory=dict)
    known_issues: dict[str, str] = field(default_factory=dict)
    usage: dict[str, dict[str, Any]] = field(default_factory=dict)

    def add(self, outcome: Outcome) -> None:
        self.runs.setdefault(outcome.scenario.id, []).append(outcome.run.passed)
        if outcome.scenario.known_issue:
            self.known_issues[outcome.scenario.id] = outcome.scenario.known_issue

    @property
    def pass_at_k(self) -> float:
        return sum(any(passes) for passes in self.runs.values()) / len(self.runs) if self.runs else 0.0

    @property
    def pass_hat_k(self) -> float:
        return sum(all(passes) for passes in self.runs.values()) / len(self.runs) if self.runs else 0.0

    def render(self) -> str:
        lines = [f"Reliability: {len(self.runs)} scenarios, k={self.k}, with the configured model"]
        for scenario_id, passes in sorted(self.runs.items(), key=lambda item: (sum(item[1]), item[0])):
            note = f"  (known issue {self.known_issues[scenario_id]})" if scenario_id in self.known_issues else ""
            lines.append(f"  {scenario_id:<40} {sum(passes)}/{len(passes)}{note}")
        lines += [f"  {'pass@k':<40} {self.pass_at_k:.0%}", f"  {'pass^k':<40} {self.pass_hat_k:.0%}"]
        dollars, tokens_in, tokens_out = run_cost(self.usage)
        tokens = f"{tokens_in:,} input and {tokens_out:,} output tokens"
        models = ", ".join(self.usage) or "no model calls"
        if dollars is None:
            lines.append(f"Run cost: unknown for {models} ({tokens})")
        else:
            lines.append(f"Run cost: ${dollars:.4f} ({tokens}, {models})")
        return "\n".join(lines)


def reliability_scenarios(scenarios: list[Scenario]) -> list[Scenario]:
    """The scenarios a real model can play: those without injected failures."""
    return [scenario for scenario in scenarios if not scenario.inject]


def run_reliability(scenarios: list[Scenario], model: Any, k: int = 5) -> Reliability:
    """Plays each reliability scenario k times with the model."""
    usage = UsageMetadataCallbackHandler()
    report = Reliability(k=k)
    with scenario_runner(CountingModel(model, usage)) as play:
        for _ in range(k):
            for scenario in reliability_scenarios(scenarios):
                report.add(play(scenario))
    report.usage = usage.usage_metadata
    return report
