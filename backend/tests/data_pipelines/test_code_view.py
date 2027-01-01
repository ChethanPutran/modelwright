"""The Code view (``codegen.write_script``): the pipeline as a script for its framework. A script, run on a source's
rows, gives the rows the engine gives (built-in frameworks and the Polars and Spark plugins); steps a framework does
not run are comments."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines import DocumentError, engine, frameworks
from backend.core.features.data_pipelines.codegen.script import write_script
from backend.core.features.data_pipelines.codegen.writer import CodeWriter
from backend.core.features.data_pipelines.steps.base import as_number

from .test_frameworks import (  # noqa: F401  (fixtures)
    CHAINS,
    FROM_TRAINING,
    OTHERS,
    SPLIT_ROWS,
    context,
    document,
    edges,
    node,
    ready,
    split_table,
    store,
    table,
)

MORE_CHAINS: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "equals_text": [("filter_rows", {"column": "city", "operator": "equals", "value": "Oslo"})],
    "not_equals_number": [("filter_rows", {"column": "score", "operator": "not_equals", "value": "9"})],
    "contains": [("filter_rows", {"column": "city", "operator": "contains", "value": "OSL"})],
    "empty": [("filter_rows", {"column": "age", "operator": "empty"})],
    "less_text_value": [("filter_rows", {"column": "score", "operator": "less", "value": "x"})],
    "drop_columns": [("select_columns", {"columns": "age", "mode": "drop"})],
    "dedupe_by": [("dedupe_rows", {"columns": "city"})],
    "drop_missing_all": [("drop_missing", {})],
    "fill_median": [("fill_missing", {"column": "score", "strategy": "median"})],
    "to_number": [("convert_type", {"column": "age", "to": "number"})],
}
ALL_CHAINS = {**CHAINS, **MORE_CHAINS}


def _cell(value: Any) -> Any:
    """A value as the engine and a script can both give it: empty as None, numbers (also as text) as floats.

    A script reads its source as its framework does (Polars reads a column of numbers and text as text), so the
    comparison is of what the steps did, not of the column types the source got.
    """
    if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
        return None
    number = as_number(value)
    return number if number is not None else value


def _rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: _cell(value) for key, value in record.items()} for record in records]


def _frame(framework: str, source: list[dict[str, Any]]) -> Any:
    """The source's rows as the framework holds them (Spark: every column as text, as a CSV is read)."""
    if framework == "python":
        return source
    if framework == "pandas":
        return pd.DataFrame(source, dtype=object)
    if framework == "polars":
        import polars as pl

        return pl.DataFrame(source, strict=False, infer_schema_length=None)
    from pyspark.sql import SparkSession
    from pyspark.sql.types import StringType, StructField, StructType

    columns = list(source[0])
    schema = StructType([StructField(name, StringType()) for name in columns])
    text = [[None if row.get(name) is None else str(row[name]) for name in columns] for row in source]
    return SparkSession.builder.getOrCreate().createDataFrame(text, schema)


def _records(framework: str, frame: Any) -> list[dict[str, Any]]:
    if framework == "python":
        return list(frame)
    if framework == "pandas":
        return list(frame.to_dict("records"))
    if framework == "polars":
        return list(frame.to_dicts())
    return [record.asDict() for record in frame.collect()]


def _run_script(text: str, framework: str, source: list[dict[str, Any]], result: str) -> list[dict[str, Any]]:
    """Runs a script with the source step's rows in place of its ``...`` and returns ``result``'s rows."""
    variable = "rows_src" if framework == "python" else "df_src"
    assert f"{variable} = ...\n" in text
    namespace: dict[str, Any] = {"SOURCE": _frame(framework, source)}
    exec(compile(text.replace(f"{variable} = ...\n", f"{variable} = SOURCE\n"), "<pipeline>", "exec"), namespace)
    return _rows(_records(framework, namespace[result]))


@pytest.mark.parametrize("framework", ["python", *OTHERS])
@pytest.mark.parametrize("name", sorted(ALL_CHAINS))
def test_a_script_gives_the_rows_the_engine_gives(
    ready: None,
    store: DatasetStore,
    table: Path,
    name: str,
    framework: str,
) -> None:
    chain = ALL_CHAINS[name]
    doc = document(table, chain, framework)
    last = f"s{len(chain) - 1}"
    run = engine.run_graph(doc, last, context(store))
    assert run.error is None
    source = [dict(row.fields) for row in run.rows("src")]
    expected = _rows([dict(row.fields) for row in run.rows(last)])

    text = write_script("reviews", doc)

    prefix = "rows" if framework == "python" else "df"
    got = _run_script(text, framework, source, f"{prefix}_{last}")
    if framework == "spark" and not name.startswith("sort"):  # a Spark DataFrame has no row order but a sort's
        got, expected = sorted(got, key=repr), sorted(expected, key=repr)
    assert got == expected


@pytest.mark.parametrize("framework", ["python", *OTHERS])
@pytest.mark.parametrize("strategy", sorted(FROM_TRAINING))
def test_a_script_fills_from_the_training_rows(
    ready: None, split_table: Path, strategy: str, framework: str
) -> None:
    column, wanted = FROM_TRAINING[strategy]
    text = write_script("t", document(split_table, [("fill_missing", {"column": column, "strategy": strategy})], framework))
    source = [dict(zip(SPLIT_ROWS[0], [c if c != "" else None for c in row], strict=True)) for row in SPLIT_ROWS[1:]]
    got = _run_script(text, framework, source, "rows_s0" if framework == "python" else "df_s0")
    assert {row["id"]: row[column] for row in got}[4] == wanted


def test_steps_the_framework_does_not_run_are_comments(table: Path) -> None:
    doc = {
        "framework": "pandas",
        "nodes": [
            node("src", "table_file", path=str(table)),
            node("more", "table_file", path=str(table)),
            node("all", "combine"),
            node("keep", "filter_rows", column="", operator="equals", value="1"),
        ],
        "edges": edges(("src", "all"), ("more", "all"), ("all", "keep")),
    }

    text = write_script("two sources", doc)

    compile(text, "<pipeline>", "exec")
    assert "# 3. all (Combine rows)\n# Runs on the built-in engine.\ndf_all = ...  # from df_src, df_more" in text
    assert f"#   path: {table}" in text
    assert "# Not complete: Enter the column\ndf_keep = df_all" in text
    assert text.startswith('"""two sources: the data pipeline as a pandas script')


def test_an_unknown_framework_or_one_without_a_code_view_is_refused(
    table: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = document(table, CHAINS["rename"], "nope")
    with pytest.raises(DocumentError, match="Unknown framework"):
        write_script("x", doc)

    silent = frameworks.DataFramework("silent", "Silent", lambda step: True)
    monkeypatch.setitem(frameworks.FRAMEWORKS, "silent", silent)
    with pytest.raises(DocumentError, match="no Code view"):
        write_script("x", document(table, CHAINS["rename"], "silent"))


def test_a_plugin_framework_writes_its_own_code(table: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    writer = CodeWriter(
        prelude="import fake", steps={"rename_columns": lambda s, src, dst: [f"{dst} = {src}.fake()"]}, variable="t"
    )
    monkeypatch.setitem(
        frameworks.FRAMEWORKS, "fake", frameworks.DataFramework("fake", "Fake", lambda step: True, code=writer)
    )

    text = write_script("x", document(table, CHAINS["rename"], "fake"))

    assert "import fake\n" in text
    assert "t_s0 = t_src.fake()" in text
