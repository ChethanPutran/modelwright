"""The Join step: two inputs matched on key columns; the first input connected is the first side."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pytest

from backend.core.features.data_pipelines import engine, step_catalog
from backend.core.features.data_pipelines.columns import input_columns

from .test_frameworks import context, edges, node, store  # noqa: F401  (a fixture)

PEOPLE = [["name", "city_id", "age"], ["Ann", "1", "30"], ["Bo", "2", "41"], ["Cy", "9", "25"], ["Di", "", "52"]]
CITIES = [["city_id", "city", "age"], ["1.0", "Oslo", "900"], ["2", "Rome", "2700"], ["2", "Roma", "2700"]]


def table(path: Path, rows: list[list[str]]) -> Path:
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    return path


def document(tmp_path: Path, keep: str = "matched", first: str = "people") -> dict[str, Any]:
    second = "cities" if first == "people" else "people"
    return {
        "nodes": [
            node("people", "table_file", path=str(table(tmp_path / "people.csv", PEOPLE))),
            node("cities", "table_file", path=str(table(tmp_path / "cities.csv", CITIES))),
            node("join", "join", on="city_id", keep=keep),
        ],
        "edges": edges((first, "join"), (second, "join")),
    }


def joined(store: Any, doc: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    run = engine.run_graph(doc, "join", context(store))
    assert run.error is None, run.error
    return [(row.id, row.fields) for row in run.rows("join")]


def test_the_catalog_says_only_the_join_tells_its_inputs_apart() -> None:
    ordered = [spec["id"] for spec in step_catalog() if spec["ordered_inputs"]]
    assert ordered == ["join"]  # the editor numbers the edges into it


def test_rows_match_on_the_key_and_a_repeated_column_gets_the_suffix(store: Any, tmp_path: Path) -> None:
    rows = joined(store, document(tmp_path))

    assert [(row_id, f["name"], f["city"], f["age"], f["age_2"]) for row_id, f in rows] == [
        ("r0", "Ann", "Oslo", 30, 900),  # "1" matches "1.0": numbers compare as numbers
        ("r1~j0", "Bo", "Rome", 41, 2700),  # two cities with id 2: one row each
        ("r1~j1", "Bo", "Roma", 41, 2700),
    ]


def test_every_row_of_the_first_input_can_be_kept(store: Any, tmp_path: Path) -> None:
    rows = joined(store, document(tmp_path, keep="all_first"))

    assert [f["name"] for _, f in rows] == ["Ann", "Bo", "Bo", "Cy", "Di"]  # Cy has no city, Di no key
    assert "city" not in dict(rows)["r2"]


def test_the_first_input_connected_is_the_first_side(store: Any, tmp_path: Path) -> None:
    rows = joined(store, document(tmp_path, first="cities"))

    assert [f["city"] for _, f in rows] == ["Oslo", "Rome", "Roma"]
    assert "age_2" in rows[0][1] and rows[0][1]["age"] == 900


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"on": "zip"}, "No column 'zip' in the first input"),
        ({"on": "name"}, "No column 'name' in the second input"),
        ({"on": ""}, "Enter the key columns"),
    ],
)
def test_bad_keys_are_named(store: Any, tmp_path: Path, change: dict[str, Any], message: str) -> None:
    doc = document(tmp_path)
    doc["nodes"][2]["settings"].update(change)
    run = engine.run_graph(doc, "join", context(store))
    assert run.error is not None and message in str(run.error)
    assert run.error.field == "on"


def test_a_join_needs_two_inputs(store: Any, tmp_path: Path) -> None:
    doc = document(tmp_path)
    doc["edges"] = edges(("people", "join"))
    run = engine.run_graph(doc, "join", context(store))
    assert run.error is not None and "two inputs; this one has 1" in str(run.error)


def test_the_key_picker_offers_the_columns_of_both_inputs(store: Any, tmp_path: Path) -> None:
    columns = input_columns(document(tmp_path), "join", context(store))

    assert {"name", "city_id", "age", "city"} <= {c["name"] for c in columns["columns"]}
