"""The generator source step, the Combine rows step and the split's synthetic-rows rule (D25 phase 1)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from backend.api.schemas.data_pipelines import DataPreview
from backend.core.engines.data_generation import GENERATOR_KINDS, default_document
from backend.core.features.data_pipelines import graph
from backend.core.features.data_pipelines.preview import build_preview
from backend.core.features.data_pipelines.rows import Row, RunContext, StepError
from backend.core.features.data_pipelines.steps.generator import (
    GeneratorStepSettings,
    generator_key,
    referenced_generators,
    run_generator,
)
from backend.core.features.data_pipelines.steps.split import SplitSettings, run_split

from .test_engine import edges, node


def _ctx(
    tmp_path: Path, generators: dict[str, dict[str, Any]] | None = None, sample_rows: int | None = None
) -> RunContext:
    def no_path(value: str) -> Path:
        raise StepError(f"no {value}")

    return RunContext(
        project_id="p",
        dataset_path=no_path,
        check_path=no_path,
        sample_rows=sample_rows,
        generators=generators or {},
        work_dir=tmp_path,
    )


def _entry(kind_id: str, **settings: Any) -> dict[str, Any]:
    document = default_document(GENERATOR_KINDS[kind_id])
    document["settings"].update(settings)
    return {"name": "gen", "revision": 2, "document": document, "latest_dataset_id": None}


def test_the_step_generates_synthetic_rows_with_the_funnel(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, {generator_key("dg_1", 0): _entry("tabular.classification")})
    result = run_generator("g", GeneratorStepSettings(generator_id="dg_1", rows=50), [], ctx)
    assert len(result.rows) == 50 and {row.variant for row in result.rows} == {"synthetic"}
    assert result.metrics is not None and result.metrics["funnel"] == {"generated": 50, "kept": 50, "dropped": {}}
    assert result.metrics["revision"] == 2 and result.metrics["kind"] == "tabular.classification"
    sampled = run_generator(
        "g", GeneratorStepSettings(generator_id="dg_1", rows=50), [], _ctx(tmp_path, ctx.generators, 7)
    )
    assert len(sampled.rows) == 7


def test_the_step_marks_rows_when_asked_and_names_missing_generators(tmp_path: Path) -> None:
    entry = _entry("timeseries.components")
    entry["document"]["output"]["mark_column"] = "is_synthetic"
    ctx = _ctx(tmp_path, {generator_key("dg_1", 3): entry})
    rows = run_generator("g", GeneratorStepSettings(generator_id="dg_1", revision=3, rows=5), [], ctx).rows
    assert all(row.fields["is_synthetic"] == 1 for row in rows)
    with pytest.raises(StepError, match="revision 4 of generator"):
        run_generator("g", GeneratorStepSettings(generator_id="dg_1", revision=4), [], ctx)
    with pytest.raises(StepError) as caught:
        run_generator("g", GeneratorStepSettings(), [], ctx)
    assert caught.value.field == "generator_id"
    with pytest.raises(StepError, match="has not written a dataset"):
        run_generator("g", GeneratorStepSettings(generator_id="dg_1", revision=3, mode="latest_dataset"), [], ctx)


def test_referenced_generators_reads_the_generator_steps() -> None:
    document = {
        "nodes": [node("a", "generator", generator_id="dg_1", revision=2), node("b", "generator"), node("c", "split")]
    }
    assert referenced_generators(document) == [("dg_1", 2)]


def test_combine_appends_every_row_and_renames_repeated_ids() -> None:
    real = [Row("r0", {"x": 1}), Row("r1", {"x": 2})]
    other = [Row("r0", {"x": 3}, variant="synthetic")]
    merged = graph.merge("transform", [real, other], append=True)
    assert [row.id for row in merged] == ["r0", "r1", "r0~in1"] and merged[2].variant == "synthetic"
    assert graph.merge("transform", [real, other]) == [Row("r0", {"x": 3}, variant="synthetic")]


def _split(rows: list[Row], **settings: Any) -> dict[str, str]:
    result = run_split("s", SplitSettings(stratified=False, **settings), rows, _ctx(Path(".")))
    return {row.id: row.fields["split"] for row in result.rows}


def test_split_keeps_synthetic_rows_in_train_when_real_rows_are_there() -> None:
    rows = [Row(f"r{i}") for i in range(20)] + [Row(f"g{i}", variant="synthetic") for i in range(30)]
    splits = _split(rows)
    assert all(splits[f"g{i}"] == "train" for i in range(30))
    assert {splits[f"r{i}"] for i in range(20)} == {"train", "validation", "test"}
    anywhere = _split(rows, synthetic_rows="any")
    assert {anywhere[f"g{i}"] for i in range(30)} != {"train"}
    only_synthetic = _split([Row(f"g{i}", variant="synthetic") for i in range(30)])
    assert set(only_synthetic.values()) == {"train", "validation", "test"}


def test_a_preview_of_synthetic_rows_fits_the_preview_contract(tmp_path: Path) -> None:
    """ISS-0536: a DataSample's label was 'original' or 'augmented', so previewing synthetic rows (the Synthesize step's
    copies, now generator rows) failed the response model."""
    document = {
        "nodes": [
            node("g", "generator", generator_id="dg_1", rows=10),
            node("out", "write_dataset", dataset="d", format="csv"),
        ],
        "edges": edges(("g", "out")),
    }
    ctx = _ctx(tmp_path, {generator_key("dg_1", 0): _entry("text.template")}, sample_rows=10)
    result = build_preview(document, "g", ctx, tmp_path / "files", "pv_1", datetime.now(UTC))
    assert {sample["label"] for sample in result["samples"]} == {"synthetic"}
    DataPreview.model_validate(result)
