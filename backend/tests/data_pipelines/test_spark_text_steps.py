"""The Spark plugin's text steps (clean, filter, near duplicates) give the rows the built-in steps give, and so do
their scripts in the Code view; the differences its module documents (``modelwright_spark.text``) hold."""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from first_party_plugins import registered, spark_ready

from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines import engine, frameworks
from backend.core.features.data_pipelines.codegen.script import write_script
from backend.core.features.data_pipelines.steps import STEPS

from .test_code_view import _rows, _run_script
from .test_frameworks import context, edges, node, store  # noqa: F401  (a fixture)
from .test_text_steps import STORY, texts  # noqa: F401  (a fixture)

pytestmark = pytest.mark.skipif(not spark_ready(), reason="needs PySpark and Java")

MORE = [
    {"id": "f", "text": f"{STORY} For more."},  # a repeat of b
    {"id": "g", "text": "   Short   but\u00a0spaced   text with HTTP://x.io and a@b.co   "},
]
CHAINS: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "clean": [("clean_text", {})],
    "clean_advanced_lower": [("clean_text", {"method": "advanced", "remove_urls": False, "lowercase": True})],
    "filter_length": [("filter_text", {"min_chars": 12, "max_chars": 200})],
    "filter_english": [("filter_text", {"min_chars": 0, "language": "en"})],
    "near_duplicates": [("remove_near_duplicates", {"threshold": 0.8})],
    "all": [
        ("clean_text", {}),
        ("filter_text", {"min_chars": 40, "language": "en"}),
        ("remove_near_duplicates", {"threshold": 0.9}),
    ],
}


@pytest.fixture(autouse=True)
def spark_plugin() -> Any:
    with registered("modelwright-spark") as plugin:
        yield plugin


@pytest.fixture
def many(texts: Path) -> Path:
    with texts.open("a") as f:
        f.write("\n" + "\n".join(json.dumps(t) for t in MORE))
    return texts


def document(path: Path, chain: list[tuple[str, dict[str, Any]]], framework: str) -> dict[str, Any]:
    nodes = [node("src", "table_file", path=str(path))]
    nodes += [node(f"s{i}", step, **settings) for i, (step, settings) in enumerate(chain)]
    ids = ["src", *(f"s{i}" for i in range(len(chain)))]
    return {"framework": framework, "nodes": nodes, "edges": edges(*pairwise(ids))}


def rows_of(store: DatasetStore, doc: dict[str, Any], last: str) -> list[tuple[str, dict[str, Any]]]:
    run = engine.run_graph(doc, last, context(store))
    assert run.error is None, run.error
    return [(row.id, row.fields) for row in run.rows(last)]


def test_spark_runs_the_text_steps_but_not_chunking() -> None:
    spark = frameworks.FRAMEWORKS["spark"]
    assert [
        s for s in ("clean_text", "filter_text", "remove_near_duplicates", "chunk_text") if spark.supports(STEPS[s])
    ] == [
        "clean_text",
        "filter_text",
        "remove_near_duplicates",
    ]


@pytest.mark.parametrize("name", sorted(CHAINS))
def test_spark_gives_the_rows_the_built_in_steps_give(store: DatasetStore, many: Path, name: str) -> None:
    last = f"s{len(CHAINS[name]) - 1}"
    expected = rows_of(store, document(many, CHAINS[name], "python"), last)
    assert expected
    assert rows_of(store, document(many, CHAINS[name], "spark"), last) == expected


@pytest.mark.parametrize("name", sorted(CHAINS))
def test_the_spark_script_gives_the_same_rows(store: DatasetStore, many: Path, name: str) -> None:
    chain = CHAINS[name]
    doc = document(many, chain, "spark")
    last = f"s{len(chain) - 1}"
    run = engine.run_graph(doc, last, context(store))
    assert run.error is None
    source = [dict(row.fields) for row in run.rows("src")]

    text = write_script("texts", doc)

    assert "Runs on the built-in engine" not in text.split("# 2.")[1]  # every text step is Spark code
    got = _run_script(text, "spark", source, f"df_{last}")
    assert sorted(got, key=repr) == sorted(_rows([dict(row.fields) for row in run.rows(last)]), key=repr)


def test_a_chain_of_near_duplicates_keeps_only_the_first_on_spark(store: DatasetStore, tmp_path: Path) -> None:
    words = [f"w{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(40)]  # distinct words: waa, wab, ...
    a, b, c = (" ".join(words[k : k + 30]) for k in (0, 2, 4))  # a ~ b and b ~ c at 0.86; a ~ c at 0.73
    path = tmp_path / "chain.jsonl"
    path.write_text("\n".join(json.dumps({"text": t}) for t in (a, b, c)))
    chain = [("remove_near_duplicates", {"threshold": 0.8})]

    built_in = [fields["text"] for _, fields in rows_of(store, document(path, chain, "python"), "s0")]
    spark = [fields["text"] for _, fields in rows_of(store, document(path, chain, "spark"), "s0")]

    assert built_in == [a, c]
    assert spark == [a]


def test_an_empty_text_passes_on_spark(store: DatasetStore, tmp_path: Path) -> None:
    path = tmp_path / "gaps.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in ({"text": "Long enough to keep, surely."}, {"text": None})))
    chain = [("filter_text", {"min_chars": 5})]

    assert len(rows_of(store, document(path, chain, "python"), "s0")) == 1
    assert len(rows_of(store, document(path, chain, "spark"), "s0")) == 2


def test_spark_text_steps_check_their_settings(store: DatasetStore, many: Path) -> None:
    for chain, message in (
        ([("clean_text", {"column": "body"})], "No column 'body'"),
        ([("filter_text", {"column": " "})], "Enter the text column"),
        ([("filter_text", {"min_chars": 10, "max_chars": 5})], "must not be shorter"),
    ):
        run = engine.run_graph(document(many, chain, "spark"), "s0", context(store))
        assert run.error is not None and message in str(run.error), (chain, run.error)
