"""The columns that reach a step: from the source, through earlier transforms, and why they are sometimes unknown."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines import DocumentError, columns, step_catalog
from data_pipelines.test_frameworks import CHAINS, context, document, store, table  # noqa: F401 - fixtures


def names(result: dict[str, Any]) -> list[str]:
    return [c["name"] for c in result["columns"]]


def test_a_step_sees_the_columns_of_the_source(store: DatasetStore, table: Path) -> None:
    doc = document(table, [("fill_missing", {})], "python")
    result = columns.input_columns(doc, "s0", context(store))
    assert names(result) == ["id", "score", "city", "age"]
    score = next(c for c in result["columns"] if c["name"] == "score")
    assert score["missing"] == 1 and score["dtype"] in ("int64", "float64")
    assert "Oslo" in next(c for c in result["columns"] if c["name"] == "city")["values"]


def test_a_step_sees_the_columns_after_an_earlier_rename(store: DatasetStore, table: Path) -> None:
    doc = document(table, [*CHAINS["rename"], ("fill_missing", {})], "python")
    result = columns.input_columns(doc, "s1", context(store))
    assert names(result) == ["id", "score", "town", "years"]


def test_no_input_or_a_failing_earlier_step_says_why(store: DatasetStore, table: Path) -> None:
    doc = document(table, [("fill_missing", {"column": "nope"})], "python")
    assert columns.input_columns(doc, "src", context(store)) == {
        "columns": [],
        "message": "Connect a step to this one to choose from its columns",
    }
    doc = document(table, [("fill_missing", {"column": "nope"}), ("sort_rows", {})], "python")
    result = columns.input_columns(doc, "s1", context(store))
    assert result["columns"] == [] and "No column 'nope'" in result["message"]
    with pytest.raises(DocumentError):
        columns.input_columns(doc, "missing", context(store))


def test_column_fields_are_marked_in_the_catalog() -> None:
    by_step = {s["id"]: {f["key"]: f.get("columns") for f in s["fields"]} for s in step_catalog()}
    assert by_step["fill_missing"]["column"] == "one"
    assert by_step["select_columns"]["columns"] == "many"
    assert by_step["rename_columns"]["mapping"] == "renames"
