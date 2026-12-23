"""Steps tagged with the kinds of rows they are for (``StepDef.modalities``): the catalog lists the tags, the kinds
follow the edges, and a step is refused an input of another kind; untagged steps and unknown inputs are never refused."""

from __future__ import annotations

from typing import Any

import pytest

from backend.core.features.data_pipelines import DocumentError, graph, step_catalog

from .test_engine import edges, node


def doc(nodes: list[dict[str, Any]], *pairs: tuple[str, str]) -> dict[str, Any]:
    return {"nodes": nodes, "edges": edges(*pairs)}


def test_the_catalog_lists_each_steps_kinds() -> None:
    kinds = {step["id"]: step["modalities"] for step in step_catalog()}
    assert kinds["image_folder"] == ["image"]
    assert kinds["table_file"] == ["tabular", "text"]
    assert kinds["resize_normalise"] == ["image"]
    assert kinds["filter_rows"] == []  # a table step works on any rows' fields
    assert kinds["generator"] == []  # what a generator gives depends on the generator


def test_kinds_follow_the_edges() -> None:
    document = doc(
        [
            node("img", "image_folder", path="pets"),
            node("rows", "table_file", path="labels.csv"),
            node("resize", "resize_normalise", size=16),
            node("keep", "filter_rows", column="label", operator="not_empty"),
            node("both", "combine"),
            node("gen", "generator"),
            node("after_gen", "dedupe_rows"),
        ],
        ("img", "resize"),
        ("resize", "keep"),
        ("keep", "both"),
        ("rows", "both"),
        ("gen", "after_gen"),
    )

    streams = graph.stream_modalities(document)

    assert streams["resize"] == {"image"}
    assert streams["keep"] == {"image"}
    assert streams["both"] == {"image", "tabular", "text"}
    assert streams["after_gen"] == frozenset()  # not known


def test_an_image_step_after_a_table_file_is_refused() -> None:
    document = doc([node("rows", "table_file", path="rows.csv"), node("crop", "center_crop")], ("rows", "crop"))

    with pytest.raises(DocumentError, match="crop works on image rows, but rows gives tabular or text rows") as exc:
        graph.check_document(document)

    assert exc.value.node_id == "crop"


@pytest.mark.parametrize(
    ("source", "settings"),
    [("image_folder", {"path": "pets"}), ("generator", {})],
)
def test_a_step_with_rows_it_can_take_or_unknown_rows_is_accepted(source: str, settings: dict[str, Any]) -> None:
    document = doc([node("src", source, **settings), node("crop", "center_crop")], ("src", "crop"))

    graph.check_document(document)


def test_rows_of_several_kinds_reach_a_step_for_one_of_them() -> None:
    document = doc(
        [
            node("img", "image_folder", path="pets"),
            node("rows", "table_file", path="rows.csv"),
            node("both", "combine"),
            node("crop", "center_crop"),
        ],
        ("img", "both"),
        ("rows", "both"),
        ("both", "crop"),
    )

    graph.check_document(document)  # the image rows are cropped; the others pass through
