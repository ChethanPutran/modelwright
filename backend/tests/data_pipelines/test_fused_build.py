"""Fused builds (the document's ``fuse``): the engine runs each run of consecutive fusable steps as one plan, and the
Spark plugin's plan gives the rows the built-in engine gives."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from first_party_plugins import registered, spark_ready

from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines import engine, frameworks
from backend.core.features.data_pipelines.rows import Row, RunContext
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult

from .test_frameworks import context, document, edges, node, store, table  # noqa: F401  (fixtures)
from .test_spark_text_steps import MORE
from .test_text_steps import TEXTS

FUSABLE = {"filter_rows", "select_columns", "dedupe_rows", "sort_rows"}


@pytest.fixture
def fake() -> Iterator[list[list[str]]]:
    """A framework ``fake`` whose plan runs the steps' row versions; yields the runs it was given."""
    calls: list[list[str]] = []

    def run_chain(chain: list[tuple[StepDef, str, Any]], rows: list[Row], ctx: RunContext) -> list[StepResult]:
        calls.append([node_id for _, node_id, _ in chain])
        results = []
        for step, node_id, settings_ in chain:
            assert step.run is not None
            rows = step.run(node_id, settings_, rows, ctx).rows
            results.append(StepResult([]))
        results[-1] = StepResult(rows)
        return results

    undo = frameworks.register_framework(
        frameworks.DataFramework(
            "fake", "Fake", supports=lambda step: True, fusable=lambda step: step.id in FUSABLE, run_chain=run_chain
        )
    )
    try:
        yield calls
    finally:
        undo()


def branching(table: Path, framework: str) -> dict[str, Any]:
    """src -> a -> b, b -> c and b -> e, c and e -> both (Combine rows): b feeds two steps, so a and b are one run."""
    return {
        "framework": framework,
        "nodes": [
            node("src", "table_file", path=str(table)),
            node("a", "dedupe_rows"),
            node("b", "filter_rows", column="score", operator="greater", value="1"),
            node("c", "select_columns", columns="id, city"),
            node("e", "sort_rows", column="city"),
            node("f", "select_columns", columns="id"),
            node("both", "combine"),
        ],
        "edges": edges(("src", "a"), ("a", "b"), ("b", "c"), ("b", "e"), ("e", "f"), ("c", "both"), ("f", "both")),
    }


def test_runs_of_fusable_steps_run_as_one_plan(fake: list[list[str]], store: DatasetStore, table: Path) -> None:
    steps: list[tuple[int, int, str]] = []

    fused = engine.run_graph(
        branching(table, "fake"), "both", context(store), on_step=lambda *a: steps.append(a), fuse=True
    )
    plain = engine.run_graph(branching(table, "fake"), "both", context(store))

    assert fused.error is None and plain.error is None
    assert fake == [["a", "b"], ["e", "f"]]  # c is alone; Combine rows is not fusable
    assert [(r.id, r.fields) for r in fused.rows("both")] == [(r.id, r.fields) for r in plain.rows("both")]
    assert [done for done, _, _ in steps] == list(range(1, 8)) and {total for _, total, _ in steps} == {7}
    stats = engine.node_stats(fused, None)
    assert stats["a"]["rows_in"] == 5 and stats["a"]["rows_out"] is None
    assert stats["a"]["outputs"] == engine.FUSED_NOTE
    assert stats["b"]["rows_in"] is None and stats["b"]["rows_out"] == len(plain.rows("b"))
    assert stats["c"] == engine.node_stats(plain, None)["c"]


def test_without_fuse_or_a_plan_every_step_runs_on_its_own(
    fake: list[list[str]], store: DatasetStore, table: Path
) -> None:
    assert engine.run_graph(branching(table, "fake"), "both", context(store)).error is None
    assert fake == []
    run = engine.run_graph(branching(table, "python"), "both", context(store), fuse=True)  # python has no plan
    assert run.error is None and not any(r.fused for r in run.runs.values())


def test_a_fused_step_error_names_its_step(fake: list[list[str]], store: DatasetStore, table: Path) -> None:
    doc = branching(table, "fake")
    doc["nodes"][2]["settings"]["column"] = ""

    run = engine.run_graph(doc, "both", context(store), fuse=True)

    assert run.error is not None and run.error.node_id == "b"


# --- Spark ------------------------------------------------------------------------------------------------------------
SPARK_CHAINS: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "sort_then_dedupe_keeps_the_first_sorted": [
        ("sort_rows", {"column": "score", "descending": True}),
        ("dedupe_rows", {"columns": "city"}),
        ("select_columns", {"columns": "id, city, score"}),
    ],
    "rename_then_filter_and_cast": [
        ("rename_columns", {"mapping": "city:town, score:points"}),
        ("filter_rows", {"column": "town", "operator": "not_empty"}),
        ("rename_columns", {"mapping": "town:place"}),
        ("convert_type", {"column": "points", "to": "text"}),
    ],
    "fill_splits_the_plan": [
        ("dedupe_rows", {}),
        ("fill_missing", {"column": "age", "strategy": "value", "value": "0"}),
        ("convert_type", {"column": "age", "to": "integer"}),
        ("sort_rows", {"column": "age"}),
    ],
    "sort_twice": [("sort_rows", {"column": "city"}), ("sort_rows", {"column": "score", "descending": True})],
}
TEXT_CHAIN = [
    ("clean_text", {}),
    ("filter_text", {"min_chars": 20, "language": "en"}),
    ("sort_rows", {"column": "id", "descending": True}),
    ("remove_near_duplicates", {"threshold": 0.8}),
]
spark_only = pytest.mark.skipif(not spark_ready(), reason="needs PySpark and Java")


def _rows(store: DatasetStore, doc: dict[str, Any], fuse: bool) -> list[tuple[str, dict[str, Any]]]:
    last = doc["nodes"][-1]["id"]
    run = engine.run_graph(doc, last, context(store), fuse=fuse)
    assert run.error is None, run.error
    if fuse and doc["framework"] == "spark":
        assert any(r.fused for r in run.runs.values())
    return [(row.id, row.fields) for row in run.rows(last)]


@spark_only
@pytest.mark.parametrize("name", sorted(SPARK_CHAINS))
def test_a_fused_spark_plan_gives_the_built_in_rows(store: DatasetStore, table: Path, name: str) -> None:
    with registered("modelwright-spark"):
        expected = _rows(store, document(table, SPARK_CHAINS[name], "python"), fuse=False)
        assert _rows(store, document(table, SPARK_CHAINS[name], "spark"), fuse=True) == expected


@spark_only
def test_a_fused_spark_text_plan_gives_the_built_in_rows(store: DatasetStore, tmp_path: Path) -> None:
    import json

    path = tmp_path / "texts.jsonl"
    path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in [*TEXTS, *MORE]))
    with registered("modelwright-spark"):
        expected = _rows(store, document(path, TEXT_CHAIN, "python"), fuse=False)
        assert expected
        assert _rows(store, document(path, TEXT_CHAIN, "spark"), fuse=True) == expected


@spark_only
def test_spark_offers_fusing_and_never_fuses_fill_missing() -> None:
    from backend.core.features.data_pipelines.steps import STEPS

    with registered("modelwright-spark"):
        spark = frameworks.FRAMEWORKS["spark"]
        assert {f["value"]: f["fuses"] for f in frameworks.framework_options()}["spark"] is True
        assert spark.fuses(STEPS["sort_rows"]) and not spark.fuses(STEPS["fill_missing"])
        assert not spark.fuses(STEPS["chunk_text"])


def test_a_build_fuses_only_when_the_document_asks(fake: list[list[str]], store: DatasetStore, table: Path) -> None:
    from backend.core.features.data_pipelines import DataPipelineBuildConfig, build_dataset

    doc = branching(table, "fake")
    doc["nodes"].append(node("out", "write_dataset", dataset="fused", format="csv"))
    doc["edges"].append({"source": "both", "target": "out"})

    def build(fuse: bool) -> dict[str, Any]:
        config = DataPipelineBuildConfig(project_id="default", document={**doc, "fuse": fuse})
        return build_dataset(
            config, execution_id=None, datasets=store, control=lambda: None, report=lambda *a, **k: None
        )

    plain = build(False)
    assert fake == []
    fused = build(True)
    assert fake == [["a", "b"], ["e", "f"]]
    assert fused["rows"] == plain["rows"] and fused["node_stats"]["a"]["rows_out"] is None
