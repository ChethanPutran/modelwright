"""Text steps (clean, filter, near duplicates, chunk) in a data pipeline, on texts from a JSON Lines table file."""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

from backend.core.features.data_pipelines import DocumentError, engine, graph
from backend.core.features.data_pipelines.rows import Row, StepError
from backend.core.features.data_pipelines.steps import STEPS

from .test_frameworks import context, edges, node, store  # noqa: F401  (a fixture)

STORY = (
    "The river valley was settled by farmers who grew wheat and barley along the banks. Over many centuries the "
    "villages grew into towns, and the towns traded grain, wool and timber with the cities of the coast."
)
TEXTS = [
    {"id": "a", "text": f"{STORY}  See https://example.org\u0007 for more [12]."},
    {"id": "b", "text": STORY + " For more."},  # the same story, almost word for word
    {"id": "c", "text": "Too short."},
    {"id": "d", "text": "Ο ποταμός κυλούσε ήσυχα μέσα από την κοιλάδα και τα χωριά μεγάλωναν γύρω του σιγά σιγά."},
    {"id": "e", "text": " ".join(f"word{i}" for i in range(50))},
]


@pytest.fixture
def texts(tmp_path: Path) -> Path:
    path = tmp_path / "texts.jsonl"
    path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in TEXTS))
    return path


def run(store: Any, path: Path, *steps: tuple[str, dict[str, Any]]) -> list[Row]:
    nodes = [node("src", "table_file", path=str(path))]
    nodes += [node(f"s{i}", step, **settings) for i, (step, settings) in enumerate(steps)]
    ids = ["src", *(f"s{i}" for i in range(len(steps)))]
    document = {"nodes": nodes, "edges": edges(*pairwise(ids))}
    result = engine.run_graph(document, ids[-1], context(store))
    assert result.error is None, result.error
    return result.rows(ids[-1])


def test_a_text_pipeline_cleans_filters_dedupes_and_chunks(store: Any, texts: Path) -> None:
    rows = run(
        store,
        texts,
        ("clean_text", {}),
        ("filter_text", {"min_chars": 40, "language": "en"}),
        ("remove_near_duplicates", {"threshold": 0.8}),
        ("chunk_text", {"size_words": 20, "overlap_words": 5}),
    )

    by_source = {row.id.split("~")[0] for row in rows}
    assert by_source == {"r0", "r4"}  # r1 repeats r0, r2 is short, r3 is not English
    first = next(row for row in rows if row.id == "r0~c0")
    assert "https://" not in first.fields["text"] and "\u0007" not in first.fields["text"]
    assert "[12]" not in " ".join(row.fields["text"] for row in rows if row.id.startswith("r0"))
    chunks = [row for row in rows if row.id.startswith("r4")]
    assert [row.fields["chunk"] for row in chunks] == [0, 1, 2]
    assert chunks[1].fields["text"].split()[:5] == chunks[0].fields["text"].split()[-5:]  # 5 shared words


def test_rows_without_the_text_column_pass_through(store: Any, texts: Path) -> None:
    step = STEPS["filter_text"]
    rows = [Row("img", {"file": "cat.png"}), Row("t", {"text": "x"})]

    result = step.run("f", step.parse("f", {"min_chars": 5}), rows, context(store))  # type: ignore[misc]

    assert [row.id for row in result.rows] == ["img"]


@pytest.mark.parametrize(
    ("step", "settings", "field"),
    [
        ("clean_text", {"column": "body"}, "column"),
        ("filter_text", {"min_chars": 10, "max_chars": 5}, "max_chars"),
        ("chunk_text", {"size_words": 10, "overlap_words": 10}, "overlap_words"),
    ],
)
def test_bad_settings_name_the_field(store: Any, step: str, settings: dict[str, Any], field: str) -> None:
    spec = STEPS[step]
    with pytest.raises(StepError) as exc:
        spec.run("n", spec.parse("n", settings), [Row("r", {"text": "hello"})], context(store))  # type: ignore[misc]
    assert exc.value.field == field


def test_text_steps_take_text_rows_only() -> None:
    images = {
        "nodes": [node("img", "image_folder", path="pets"), node("clean", "clean_text")],
        "edges": edges(("img", "clean")),
    }
    with pytest.raises(DocumentError, match="clean works on text rows, but img gives image rows"):
        graph.check_document(images)
