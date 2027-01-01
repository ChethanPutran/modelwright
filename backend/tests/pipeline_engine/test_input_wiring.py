"""Which step supplies each input, resolved on a document the way a run resolves it."""

from typing import Any

import pytest

from backend.core.pipeline.engine.input_wiring import explain_inputs


def node(node_id: str, stage: str, **settings: Any) -> dict[str, Any]:
    return {"id": node_id, "type": stage, "name": node_id.title(), "settings": settings}


CHAIN_EDGES = [{"source": "f", "target": "g"}, {"source": "g", "target": "t"}, {"source": "t", "target": "e"}]
CHAIN = [
    node("f", "featurize", dataset_path="/data/series.csv"),
    node("g", "model_graph"),
    node("t", "training"),
    node("e", "evaluation"),
]


def by_field(items: list[Any]) -> dict[str, Any]:
    return {i.field: i for i in items}


def test_training_takes_its_dataset_from_the_featurize_step_behind_the_model_graph() -> None:
    wired = by_field(explain_inputs(CHAIN, CHAIN_EDGES)["t"])
    assert (wired["dataset_path"].status, wired["dataset_path"].source_id, wired["dataset_path"].direct) == (
        "wired",
        "f",
        False,
    )
    assert (wired["graph_artifact"].source_id, wired["graph_artifact"].direct) == ("g", True)


def test_an_optional_artifact_is_claimed_only_through_an_arrow() -> None:
    wired = by_field(explain_inputs(CHAIN, CHAIN_EDGES)["t"])
    assert wired["tokenizer_path"].status == "optional" and wired["tokenizer_path"].source_id is None


def test_evaluation_takes_the_trained_model_and_a_typed_path_stays_literal() -> None:
    steps = explain_inputs(CHAIN, CHAIN_EDGES)
    assert by_field(steps["e"])["model_path"].source_id == "t"
    assert by_field(steps["f"])["dataset_path"].status == "literal"
    assert by_field(steps["f"])["dataset_path"].literal == "/data/series.csv"


def test_a_stage_reference_wins_and_a_missing_required_input_is_reported() -> None:
    steps = explain_inputs(
        [
            node("a", "featurize", dataset_path="/d.csv"),
            node("b", "featurize", dataset_path="/e.csv"),
            node("t", "training", dataset_path="@stage:a:data"),
            node("lone", "evaluation"),
        ],
        [{"source": "b", "target": "t"}],
    )
    assert by_field(steps["t"])["dataset_path"].source_id == "a"
    assert by_field(steps["lone"])["model_path"].status == "missing"


def test_scoring_a_predictions_file_asks_for_no_model() -> None:
    steps = explain_inputs([node("e", "evaluation", score_predictions=True, dataset_path="/p.jsonl")], [])
    assert list(by_field(steps["e"])) == ["dataset_path"]


def test_a_benchmark_asks_for_no_dataset() -> None:
    steps = explain_inputs([node("e", "evaluation", benchmark="gsm8k", model_path="/m")], [])
    assert list(by_field(steps["e"])) == ["model_path"]


@pytest.mark.parametrize(
    ("stage", "form"),
    [("tokenization", "corpus_path"), ("finetuning", "dataset"), ("finetuning", "base_model"), ("optimization", "input_model")],
)
def test_an_input_is_shown_and_set_under_its_form_name(stage: str, form: str) -> None:
    """The canvas writes a chosen input to ``field``, which must be the name the form and the job builder read (ISS-0619)."""
    nodes = [{"id": "a", "type": stage, "name": "A", "settings": {form: "/data/chosen"}}]
    found = next(i for i in explain_inputs(nodes, [])["a"] if i.field == form)
    assert (found.status, found.literal) == ("literal", "/data/chosen")


def test_a_reward_model_step_supplies_the_reward_and_not_the_base_model() -> None:
    nodes = [
        {"id": "reward", "type": "finetuning", "name": "Reward", "settings": {"method": "reward_model"}},
        {"id": "ppo", "type": "finetuning", "name": "PPO", "settings": {"method": "ppo"}},
    ]
    found = {i.field: i.source_id for i in explain_inputs(nodes, [{"source": "reward", "target": "ppo"}])["ppo"]}
    assert found == {"base_model": None, "reward_model": "reward", "dataset": None}
