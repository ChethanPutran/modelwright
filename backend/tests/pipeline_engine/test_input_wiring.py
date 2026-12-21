"""Which step supplies each input, resolved on a document the way a run resolves it."""

from typing import Any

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
