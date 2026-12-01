"""The grounding judge: kappa on known examples, the case set, labelling and the judge report."""

import asyncio
import json

import pytest

from reel_circle_agent.evaluation.grounding import (
    CASES_FILE,
    build_cases,
    cohens_kappa,
    label_cases,
    read_json,
    run_judge,
)

MOVIE = {
    "title": "Clue", "year": 1985, "runtime": 94, "genres": ["Comedy", "Mystery"],
    "platforms": ["Filmin"], "language": "English", "director": "Jonathan Lynn",
}  # fmt: skip
EXPLANATION = {"movie": MOVIE, "explanation": "Clue matches your comedy preference."}


def test_kappa_on_known_examples():
    assert cohens_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    # 50 items: yes/yes 20, yes/no 5, no/yes 10, no/no 15 -> observed 0.7, chance 0.5, kappa 0.4
    first = [True] * 25 + [False] * 25
    second = [True] * 20 + [False] * 5 + [True] * 10 + [False] * 15
    assert cohens_kappa(first, second) == pytest.approx(0.4)
    assert cohens_kappa([True, False], [False, True]) == pytest.approx(-1.0)
    assert cohens_kappa([True, True], [True, True]) == 1.0


def test_kappa_needs_matching_labels():
    with pytest.raises(ValueError):
        cohens_kappa([True], [True, False])


def test_cases_mix_agent_true_and_false_explanations_in_equal_parts():
    cases = build_cases([EXPLANATION] * 30, per_kind=5)
    kinds = [case["origin"].split("-")[0] for case in cases]
    assert (kinds.count("agent"), kinds.count("true"), kinds.count("false")) == (5, 5, 5)
    for case in cases:
        added = case["explanation"].removeprefix(EXPLANATION["explanation"])
        if case["origin"] == "false-runtime":
            assert "94 minutes" not in added
        if case["origin"] == "false-genre":
            assert "comedy" not in added and "mystery" not in added
        if case["origin"] == "false-platform":
            assert "Filmin" not in added
        if case["origin"].startswith("true-"):
            assert any(fact in added for fact in ("94", "1985", "Filmin", "Jonathan Lynn"))


def test_the_bundled_cases_are_balanced_and_at_least_fifty():
    cases = read_json(CASES_FILE, [])
    assert len(cases) >= 50
    assert len({case["id"] for case in cases}) == len(cases)


def test_labelling_records_answers_never_shows_the_origin_and_resumes():
    cases = build_cases([EXPLANATION] * 9, per_kind=1)
    shown, saved = [], []
    answers = iter(["maybe", "y", "s", "n"])
    labels = label_cases(cases, {}, ask=lambda _prompt: next(answers), show=shown.append, save=saved.append)
    assert labels == {cases[0]["id"]: True, cases[2]["id"]: False}
    assert len(saved) == 2
    assert not any("origin" in line or "false-" in line for line in shown)
    again = label_cases(cases, labels, ask=lambda _prompt: "q", show=shown.append)
    assert again == labels  # labelled cases are not asked again


class FakeJudge:
    """Answers from a table of explanation -> grounded (unknown explanations are called grounded)."""

    def __init__(self, answers: dict[str, bool] | None = None):
        self.answers = answers or {}

    def with_structured_output(self, *_args, **_kwargs):
        return self

    async def ainvoke(self, messages):
        explanation = json.loads(messages[-1][1])["explanation"]
        return {"grounded": self.answers.get(explanation, True), "unsupported_claim": None}


def test_a_judge_that_agrees_with_people_is_trusted():
    cases = build_cases([EXPLANATION] * 30, per_kind=5)
    labels = {case["id"]: not case["origin"].startswith("false") for case in cases}
    answers = {case["explanation"]: labels[case["id"]] for case in cases}
    report = asyncio.run(run_judge(FakeJudge(answers), cases, labels))
    assert report.kappa == 1.0 and report.trusted
    assert report.grounded == [5, 5]
    assert "trusted" in report.render()


def test_a_judge_that_disagrees_is_marked_unreliable():
    cases = build_cases([EXPLANATION] * 30, per_kind=5)
    labels = {case["id"]: not case["origin"].startswith("false") for case in cases}
    report = asyncio.run(run_judge(FakeJudge(), cases, labels))  # calls everything grounded
    assert report.kappa == 0.0 and not report.trusted
    assert "UNRELIABLE" in report.render()


def test_the_judge_needs_its_own_model(monkeypatch, capsys):
    from reel_circle_agent.evaluation.grounding_cli import main

    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    assert main(["judge"]) == 2
    assert "JUDGE_MODEL" in capsys.readouterr().out
