"""Data pipeline frameworks: pandas, Polars and the Spark plugin give the same rows as the built-in engine (ISS-0358,
ISS-0554); plugins add and remove frameworks."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from first_party_plugins import polars_ready, registered, spark_ready

from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines import DocumentError, engine, frameworks, graph, step_catalog
from backend.core.features.data_pipelines.context import make_context
from backend.core.features.data_pipelines.rows import RunContext
from backend.core.features.plugins.context import PluginContext, PluginError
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


# Polars and Spark are the first-party plugins in plugins/, loaded from the repository when Polars, or PySpark and
# Java, are there.
BUILT_IN = {name: frameworks.FRAMEWORKS[name] for name in ("python", "pandas")}
OTHERS = [
    "pandas",
    pytest.param("polars", marks=pytest.mark.skipif(not polars_ready(), reason="needs Polars")),
    pytest.param("spark", marks=pytest.mark.skipif(not spark_ready(), reason="needs PySpark and Java")),
]


@pytest.fixture
def ready(request: pytest.FixtureRequest) -> Iterator[None]:
    """Registers the framework a test is parametrized with when it comes from a plugin."""
    framework = request.node.callspec.params.get("framework")
    if framework in ("polars", "spark"):
        with registered(f"modelwright-{framework}"):
            yield
    else:
        yield


def rows_of(store: DatasetStore, table: Path, chain: list[tuple[str, dict[str, Any]]], framework: str) -> list[Any]:
    run = engine.run_graph(document(table, chain, framework), f"s{len(chain) - 1}", context(store))
    assert run.error is None, (framework, run.error)
    return [(row.id, row.fields) for row in run.rows(f"s{len(chain) - 1}")]


@pytest.mark.parametrize("framework", OTHERS)
@pytest.mark.parametrize("name", sorted(CHAINS))
def test_every_framework_gives_the_same_rows(
    ready: None, store: DatasetStore, table: Path, name: str, framework: str
) -> None:
    expected = rows_of(store, table, CHAINS[name], "python")
    assert expected  # not trivially equal because both are empty
    assert rows_of(store, table, CHAINS[name], framework) == expected


TYPED = [
    {"id": 1, "score": 5, "ratio": 0.5, "ok": True, "city": "Oslo", "mixed": 1, "tags": ["a"]},
    {"id": 2, "score": 9, "ratio": None, "ok": False, "city": "", "mixed": "x", "tags": ["b"]},
    {"id": 3, "score": None, "ratio": 2.5, "ok": None, "city": "oslo", "mixed": 2.5, "tags": []},
    {"id": 4, "score": 12, "ratio": 2.5, "ok": True, "city": "Paris", "mixed": None, "tags": ["a"]},
    {"id": 4, "score": 12, "ratio": 2.5, "ok": True, "city": "Paris", "mixed": None, "tags": ["a"]},
]
TYPED_CHAINS: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "filter_number": [("filter_rows", {"column": "score", "operator": "greater_or_equal", "value": "9"})],
    "filter_text": [("filter_rows", {"column": "city", "operator": "contains", "value": "OSL"})],
    "filter_mixed": [("filter_rows", {"column": "mixed", "operator": "equals", "value": "1"})],
    "filter_empty": [("filter_rows", {"column": "ratio", "operator": "empty"})],
    "dedupe": [("dedupe_rows", {})],
    "select_keeps_types": [("select_columns", {"columns": "id, ok, mixed, tags"})],
    "fill_float": [("fill_missing", {"column": "ratio", "strategy": "value", "value": "1.5"})],
    "fill_median": [("fill_missing", {"column": "score", "strategy": "median"})],
    "fill_text": [("fill_missing", {"column": "city", "strategy": "value", "value": "none"})],
    "sort_mixed": [("sort_rows", {"column": "mixed"})],
    "sort_ratio": [("sort_rows", {"column": "ratio", "descending": True})],
    "cast_bool_text": [("convert_type", {"column": "ok", "to": "text"})],
    "cast_int": [("convert_type", {"column": "ratio", "to": "integer"})],
    "rename_swap": [("rename_columns", {"mapping": "score:ratio"})],
}


@pytest.fixture
def typed_table(tmp_path: Path) -> Path:
    path = tmp_path / "typed.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in TYPED))
    return path


# pandas keeps types too: its frames hold object columns (ISS-0555).
TYPED_FRAMEWORKS = OTHERS


@pytest.mark.parametrize("framework", TYPED_FRAMEWORKS)
@pytest.mark.parametrize("name", sorted(TYPED_CHAINS))
def test_typed_values_keep_their_types(
    ready: None, store: DatasetStore, typed_table: Path, name: str, framework: str
) -> None:
    expected = rows_of(store, typed_table, TYPED_CHAINS[name], "python")
    got = rows_of(store, typed_table, TYPED_CHAINS[name], framework)
    assert got == expected
    assert [[type(v) for v in f.values()] for _, f in got] == [[type(v) for v in f.values()] for _, f in expected]


# Rows with different fields, as after Combine rows or from JSON lines without some keys (ISS-0558).
RAGGED = [
    {"id": 1, "city": "Oslo", "score": 5},
    {"id": 2, "score": 9},
    {"id": 3, "city": "Rome"},
    {"id": 4, "city": None, "score": 1},
]
RAGGED_CHAINS: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "filter": [("filter_rows", {"column": "id", "operator": "greater", "value": "1"})],
    "sort": [("sort_rows", {"column": "score"})],
    "select": [("select_columns", {"columns": "id, city"})],
    "rename": [("rename_columns", {"mapping": "city:town"})],
    "cast": [("convert_type", {"column": "score", "to": "text"})],
    "fill": [("fill_missing", {"column": "city", "strategy": "value", "value": "none"})],
}


@pytest.fixture
def ragged_table(tmp_path: Path) -> Path:
    path = tmp_path / "ragged.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in RAGGED))
    return path


@pytest.mark.parametrize("framework", OTHERS)
@pytest.mark.parametrize("name", sorted(RAGGED_CHAINS))
def test_rows_keep_only_the_fields_they_had(
    ready: None, store: DatasetStore, ragged_table: Path, name: str, framework: str
) -> None:
    expected = rows_of(store, ragged_table, RAGGED_CHAINS[name], "python")
    assert rows_of(store, ragged_table, RAGGED_CHAINS[name], framework) == expected


def test_only_the_built_in_frameworks_without_plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(frameworks, "FRAMEWORKS", dict(BUILT_IN))  # whatever plugins this process loaded
    assert [f["value"] for f in frameworks.framework_options()] == ["python", "pandas"]
    for name in ("polars", "spark"):
        with pytest.raises(DocumentError, match="come with a plugin"):
            graph.check_document({"framework": name, "nodes": [], "edges": []})


def test_a_plugin_adds_a_framework_and_disabling_removes_it() -> None:
    fake = frameworks.DataFramework("fake", "Fake", supports=lambda step: step.id == "sort_rows")
    context = PluginContext("fake-plugin", ["data_framework"])
    context.register_data_framework(fake)
    try:
        assert "fake" in {f["value"] for f in frameworks.framework_options()}
        listed = {s["id"]: s["frameworks"] for s in step_catalog()}
        assert "fake" in listed["sort_rows"] and "fake" not in listed["filter_rows"]
        graph.check_document({"framework": "fake", "nodes": [], "edges": []})
        with pytest.raises(PluginError, match="already registered"):
            PluginContext("other", ["data_framework"]).register_data_framework(fake)
    finally:
        context.rollback()
    assert "fake" not in {f["value"] for f in frameworks.framework_options()}
    with pytest.raises(PluginError, match="does not declare the kind"):
        PluginContext("components-only", ["component"]).register_data_framework(fake)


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


SPLIT_ROWS = [
    ["id", "score", "city", "split"],
    [1, 2, "Oslo", "train"],
    [2, 4, "Rome", "train"],
    [3, 9, "Rome", "train"],
    [4, "", "", "train"],
    [5, 100, "Paris", "test"],
    [6, 200, "Paris", "test"],
    [7, "", "Paris", "validation"],
]
FROM_TRAINING = {"mean": ("score", 5), "median": ("score", 4), "most_frequent": ("city", "Rome")}


@pytest.fixture
def split_table(tmp_path: Path) -> Path:
    path = tmp_path / "split.csv"
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(SPLIT_ROWS)
    return path


@pytest.mark.parametrize("framework", ["python", *OTHERS])
@pytest.mark.parametrize("strategy", sorted(FROM_TRAINING))
def test_a_computed_fill_comes_from_the_training_rows(
    ready: None, store: DatasetStore, split_table: Path, strategy: str, framework: str
) -> None:
    """No validation or test value reaches a training row (ISS-0724)."""
    column, wanted = FROM_TRAINING[strategy]
    chain = [("fill_missing", {"column": column, "strategy": strategy})]
    run = engine.run_graph(document(split_table, chain, framework), "s0", context(store))
    assert run.error is None and run.runs["s0"].result.warnings == []
    assert {row.fields["id"]: row.fields[column] for row in run.rows("s0")}[4] == wanted


@pytest.mark.parametrize("framework", ["python", *OTHERS])
def test_a_fill_with_no_training_value_says_so(
    ready: None, store: DatasetStore, split_table: Path, framework: str
) -> None:
    chain: list[tuple[str, dict[str, Any]]] = [
        ("filter_rows", {"column": "id", "operator": "greater", "value": "3"}),
        ("fill_missing", {"column": "score", "strategy": "mean"}),
    ]
    run = engine.run_graph(document(split_table, chain, framework), "s1", context(store))
    assert "no values in the training rows" in str(run.error)


@pytest.mark.parametrize("framework", ["python", *OTHERS])
def test_a_fill_computed_without_a_split_warns(
    ready: None, store: DatasetStore, table: Path, framework: str
) -> None:
    def warnings(settings_: dict[str, Any]) -> list[Any]:
        run = engine.run_graph(document(table, [("fill_missing", settings_)], framework), "s0", context(store))
        assert run.error is None
        return run.runs["s0"].result.warnings

    [(message, field)] = warnings({"column": "score", "strategy": "mean"})
    assert "Split step before" in message and field == "strategy"
    assert warnings({"column": "score", "strategy": "value", "value": "0"}) == []
    assert warnings({"column": "id", "strategy": "mean"}) == []  # nothing is empty


def test_a_cast_that_loses_values_warns(store: DatasetStore, table: Path) -> None:
    run = engine.run_graph(document(table, CHAINS["to_integer"], "python"), "s0", context(store))
    assert run.error is None and "not numbers" in run.runs["s0"].result.warnings[0][0]


def test_framework_is_validated_and_kept_in_the_yaml(table: Path) -> None:
    graph.check_document(document(table, CHAINS["rename"], "pandas"))
    with pytest.raises(DocumentError, match="Unknown framework"):
        graph.check_document(document(table, CHAINS["rename"], "dask"))
    assert "framework: pandas" in graph.yaml_text("t", document(table, CHAINS["rename"], "pandas"))
    assert frameworks.framework_of({"nodes": []}) == "python"  # documents saved before the setting existed


def test_the_catalog_lists_the_new_steps() -> None:
    ids = {s["id"] for s in step_catalog()}
    assert {"drop_missing", "fill_missing", "rename_columns", "sort_rows", "convert_type"} <= ids
