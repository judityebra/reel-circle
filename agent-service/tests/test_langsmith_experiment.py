"""The LangSmith adapter against a fake client: no network."""

import copy
import uuid
from types import SimpleNamespace

from reel_circle_agent.evaluation.langsmith_experiment import DATASET_NAME, run_experiment, sync_dataset
from reel_circle_agent.evaluation.runner import Scenario, load_scenarios, run_scenarios


class FakeClient:
    """The few LangSmith client calls the adapter makes, kept in memory."""

    def __init__(self):
        self.datasets: dict[str, SimpleNamespace] = {}
        self.examples: dict[str, SimpleNamespace] = {}
        self.calls: list[str] = []

    def has_dataset(self, *, dataset_name):
        return dataset_name in self.datasets

    def read_dataset(self, *, dataset_name):
        return self.datasets[dataset_name]

    def create_dataset(self, name, *, description):
        self.datasets[name] = SimpleNamespace(id=uuid.uuid4(), name=name, description=description)
        return self.datasets[name]

    def list_examples(self, *, dataset_id):
        return [example for example in self.examples.values() if example.dataset_id == dataset_id]

    def create_example(self, *, inputs, metadata, dataset_id):
        self.calls.append(f"create {metadata['scenario_id']}")
        example_id = str(uuid.uuid4())
        self.examples[example_id] = SimpleNamespace(
            id=example_id, inputs=copy.deepcopy(inputs), metadata=metadata, dataset_id=dataset_id
        )

    def update_example(self, example_id, *, inputs, metadata):
        self.calls.append(f"update {metadata['scenario_id']}")
        self.examples[example_id].inputs = copy.deepcopy(inputs)

    def delete_example(self, example_id):
        self.calls.append(f"delete {self.examples[example_id].metadata['scenario_id']}")
        del self.examples[example_id]


def fake_evaluate(client):
    """Does what langsmith.evaluate does with our arguments, without uploading anything."""

    def evaluate(target, *, data, evaluators, summary_evaluators, num_repetitions, client, **options):
        dataset = client.read_dataset(dataset_name=data)
        outputs = [
            target(example.inputs) for example in client.list_examples(dataset_id=dataset.id)
            for _ in range(num_repetitions)
        ]  # fmt: skip
        rows = [result for output in outputs for evaluator in evaluators for result in evaluator(output)["results"]]
        summary = {r["key"]: r["score"] for e in summary_evaluators for r in e(outputs)["results"]}
        return SimpleNamespace(rows=rows, summary=summary, options=options)

    return evaluate


def _scenario(id: str, message: str, **expect) -> Scenario:
    return Scenario.from_dict({"id": id, "lang": "en", "tags": [], "turns": [{"message": message, "expect": expect}]})


def test_syncing_twice_keeps_one_example_per_scenario():
    client = FakeClient()
    scenarios = [_scenario("a", "Something funny"), _scenario("b", "No horror")]
    sync_dataset(client, scenarios)
    sync_dataset(client, scenarios)
    assert client.calls == ["create a", "create b"]
    assert len(client.examples) == 2 and DATASET_NAME in client.datasets


def test_syncing_updates_changed_scenarios_and_deletes_removed_ones():
    client = FakeClient()
    sync_dataset(client, [_scenario("a", "Something funny"), _scenario("b", "No horror")])
    sync_dataset(client, [_scenario("a", "Something funny tonight")])
    assert client.calls[2:] == ["update a", "delete b"]
    [example] = client.examples.values()
    assert example.inputs["scenario"]["turns"][0]["message"] == "Something funny tonight"


def test_experiment_scores_match_the_local_scorecard():
    scenarios = load_scenarios()
    client = FakeClient()
    results = run_experiment(client, scenarios, evaluate=fake_evaluate(client))
    scorecard = run_scenarios(scenarios)
    assert results.summary["scenario_pass_rate"] == scorecard.scenario_pass_rate
    passed = [row["score"] for row in results.rows if row["key"] == "scenario_passed"]
    gating_and_known = scorecard.passed_scenarios + len(scorecard.fixed_known_issues)
    assert (len(passed), sum(passed)) == (len(scenarios), gating_and_known)
    assert results.options["experiment_prefix"].startswith("reel-eval-")
    assert results.options["max_concurrency"] == 0
    assert "pass@k" not in results.summary  # one run each


def test_repeated_runs_report_pass_at_k_and_pass_hat_k():
    client = FakeClient()
    scenarios = [_scenario("ok", "Something funny", preferences={"genres": ["Comedy"]})]
    scenarios.append(_scenario("wrong", "Something funny", preferences={"genres": ["Horror"]}))
    results = run_experiment(client, scenarios, repetitions=3, evaluate=fake_evaluate(client))
    assert results.summary["pass@k"] == 0.5
    assert results.summary["pass^k"] == 0.5


def test_langsmith_needs_an_api_key(monkeypatch, tmp_path, capsys):
    from reel_circle_agent.evaluation.cli import main

    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    (tmp_path / "s.json").write_text(
        '{"id": "s", "lang": "en", "tags": [], "turns": [{"message": "Something funny", "expect": {}}]}',
        encoding="utf-8",
    )
    assert main(["--scenarios", str(tmp_path), "--langsmith"]) == 2
    assert "LANGSMITH_API_KEY" in capsys.readouterr().out
