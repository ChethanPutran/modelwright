"""Data pipeline frameworks: the pandas engine gives the same rows as the built-in one; Spark is not available yet."""

from __future__ import annotations

import csv
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines import DocumentError, engine, frameworks, graph, step_catalog
from backend.core.features.data_pipelines.context import make_context
from backend.core.features.data_pipelines.rows import RunContext
from backend.core.platform.config import settings

ROWS = [
    ["id", "score", "city", "age"],
    [1, 5, "Oslo", "30"],
    [2, 9, "Rome", ""],
    [2, 9, "Rome", ""],
    [3, "", "oslo", "x"],
    [4, 12, "Paris", "41"],
]
CHAINS: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "filter_select_dedupe": [
        ("dedupe_rows", {}),
        ("filter_rows", {"column": "score", "operator": "greater", "value": "6"}),
        ("select_columns", {"columns": "id, city"}),
    ],
    "drop_missing": [("drop_missing", {"columns": "score"})],
    "fill_mean": [("fill_missing", {"column": "score", "strategy": "mean"})],
    "fill_value": [("fill_missing", {"column": "age", "strategy": "value", "value": "0"})],
    "fill_mode": [("fill_missing", {"column": "city", "strategy": "most_frequent"})],
    "rename": [("rename_columns", {"mapping": "city:town, age:years"})],
    "sort_desc": [("sort_rows", {"column": "score", "descending": True})],
    "sort_text": [("sort_rows", {"column": "city"})],
    "to_integer": [("convert_type", {"column": "age", "to": "integer"})],
    "to_text": [("convert_type", {"column": "score", "to": "text"})],
}


def node(node_id: str, step: str, **settings_: Any) -> dict[str, Any]:
    return {"id": node_id, "step": step, "title": node_id, "settings": settings_, "position": {"x": 0, "y": 0}}


def edges(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"source": s, "target": t} for s, t in pairs]


def context(store: DatasetStore) -> RunContext:
    return make_context("default", store, lambda: None, None)


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DatasetStore:
    monkeypatch.setattr(settings, "RUNTIME_PATH", str(tmp_path))
    return DatasetStore(tmp_path / "uploads", 2**22)


@pytest.fixture
def table(tmp_path: Path) -> Path:
    path = tmp_path / "rows.csv"
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(ROWS)
    return path


def document(table: Path, chain: list[tuple[str, dict[str, Any]]], framework: str) -> dict[str, Any]:
    nodes = [node("src", "table_file", path=str(table))]
    nodes += [node(f"s{i}", step, **settings_) for i, (step, settings_) in enumerate(chain)]
    ids = ["src", *(f"s{i}" for i in range(len(chain)))]
    return {"framework": framework, "nodes": nodes, "edges": edges(*pairwise(ids))}


@pytest.mark.parametrize("name", sorted(CHAINS))
def test_pandas_and_python_give_the_same_rows(store: DatasetStore, table: Path, name: str) -> None:
    results = {}
    for framework in ("python", "pandas"):
        doc = document(table, CHAINS[name], framework)
        run = engine.run_graph(doc, f"s{len(CHAINS[name]) - 1}", context(store))
        assert run.error is None, (framework, run.error)
        results[framework] = [(row.id, row.fields) for row in run.rows(f"s{len(CHAINS[name]) - 1}")]
    assert results["pandas"] == results["python"]
    assert results["python"]  # not trivially equal because both are empty


def test_the_new_steps_do_what_they_say(store: DatasetStore, table: Path) -> None:
    def rows(chain: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
        run = engine.run_graph(document(table, chain, "pandas"), f"s{len(chain) - 1}", context(store))
        assert run.error is None
        return [row.fields for row in run.rows(f"s{len(chain) - 1}")]

    assert [r["id"] for r in rows(CHAINS["drop_missing"])] == [1, 2, 2, 4]
    assert [r["id"] for r in rows(CHAINS["sort_desc"])] == [4, 2, 2, 1, 3]  # the empty score goes last
    assert {r["score"] for r in rows(CHAINS["fill_mean"])} == {5, 9, 12, 8.75}
    assert rows(CHAINS["rename"])[0].keys() == {"id", "score", "town", "years"}
    assert [r["age"] for r in rows(CHAINS["to_integer"])] == [30, None, None, None, 41]


def test_a_cast_that_loses_values_warns(store: DatasetStore, table: Path) -> None:
    run = engine.run_graph(document(table, CHAINS["to_integer"], "python"), "s0", context(store))
    assert run.error is None and "not numbers" in run.runs["s0"].result.warnings[0][0]


def test_framework_is_validated_and_kept_in_the_yaml(table: Path) -> None:
    graph.check_document(document(table, CHAINS["rename"], "pandas"))
    with pytest.raises(DocumentError, match="Apache Spark cannot be used yet"):
        graph.check_document(document(table, CHAINS["rename"], "spark"))
    with pytest.raises(DocumentError, match="Unknown framework"):
        graph.check_document(document(table, CHAINS["rename"], "dask"))
    assert "framework: pandas" in graph.yaml_text("t", document(table, CHAINS["rename"], "pandas"))
    assert frameworks.framework_of({"nodes": []}) == "python"  # documents saved before the setting existed


def test_the_catalog_lists_the_new_steps() -> None:
    ids = {s["id"] for s in step_catalog()}
    assert {"drop_missing", "fill_missing", "rename_columns", "sort_rows", "convert_type"} <= ids
