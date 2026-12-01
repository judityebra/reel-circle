"""Repeated runs with a chat model: pass@k, pass^k and run cost, with fake models (no network)."""

from reel_circle_agent.evaluation.reliability import run_cost, run_reliability
from reel_circle_agent.evaluation.runner import Scenario

NOTHING = {
    "genres": [], "excludedGenres": [], "platforms": [], "moods": [], "maxRuntime": None, "yearRange": None,
    "languages": [], "peopleCount": None, "viewingContext": None, "clarificationQuestion": None,
}  # fmt: skip


class FakeChatModel:
    """Answers every call with the next genre in turn (cycling), like a model that is sometimes wrong."""

    def __init__(self, *genres: str):
        self.genres, self.calls = genres, 0

    def with_structured_output(self, *_args, **_kwargs):
        return self

    async def ainvoke(self, _messages):
        genre = self.genres[self.calls % len(self.genres)]
        self.calls += 1
        return NOTHING | {"genres": [genre]}


def _funny(id: str = "funny", **extra) -> Scenario:
    turn = {"message": "Something funny", "expect": {"preferences": {"genres": ["Comedy"]}}}
    return Scenario.from_dict({"id": id, "lang": "en", "tags": [], "turns": [turn], **extra})


def test_a_steady_model_passes_every_run():
    report = run_reliability([_funny()], FakeChatModel("Comedy"), k=3)
    assert report.runs == {"funny": [True, True, True]}
    assert (report.pass_at_k, report.pass_hat_k) == (1.0, 1.0)


def test_a_flaky_model_passes_at_k_but_not_every_time():
    report = run_reliability([_funny()], FakeChatModel("Comedy", "Horror"), k=4)
    assert report.runs == {"funny": [True, False, True, False]}
    assert (report.pass_at_k, report.pass_hat_k) == (1.0, 0.0)
    assert "funny" in report.render() and "pass^k" in report.render()


def test_the_model_replaces_scripts_but_not_injected_failures():
    scripted = _funny("scripted", model=[NOTHING | {"genres": ["Horror"]}])
    injected = _funny("injected", inject={"qdrant": "http-500"})
    model = FakeChatModel("Comedy")
    report = run_reliability([scripted, injected], model, k=2)
    assert report.runs == {"scripted": [True, True]}  # the real model answered, not the script
    assert model.calls == 2


def test_run_cost_prices_tokens_by_model_name(monkeypatch):
    monkeypatch.delenv("REEL_EVAL_PRICE_PER_MILLION", raising=False)
    usage = {"gpt-4.1-mini-2025-04-14": {"input_tokens": 1_000_000, "output_tokens": 500_000}}
    assert run_cost(usage) == (1.2, 1_000_000, 500_000)
    other = {"openai/gpt-oss-20b": {"input_tokens": 2_000_000, "output_tokens": 1_000_000}}
    assert run_cost(other) == (None, 2_000_000, 1_000_000)
    monkeypatch.setenv("REEL_EVAL_PRICE_PER_MILLION", "0.5,2")
    assert run_cost(other) == (3.0, 2_000_000, 1_000_000)


def test_reliability_is_skipped_cleanly_without_a_model(monkeypatch, capsys):
    from reel_circle_agent.evaluation.cli import main
    from reel_circle_agent.model_extraction import configured_chat_model

    for name in ("AGENT_MODEL", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    configured_chat_model.cache_clear()
    try:
        assert main(["--reliability"]) == 0
    finally:
        configured_chat_model.cache_clear()
    assert "skipped" in capsys.readouterr().out
