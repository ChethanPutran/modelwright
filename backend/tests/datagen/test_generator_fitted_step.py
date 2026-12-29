"""A generator that learns from a table, inside data pipelines (D25 phase 4a): the step loads the real table before the
run, previews fit on a sample, column lookups fit nothing, and a build keeps the fit's details in its metrics."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest
from data_pipelines.test_engine import context, store  # noqa: F401  (fixture)

from backend.core.engines.data_generation import DEFAULT_PREVIEW_ROWS, GENERATOR_KINDS, default_document
from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines.generator_refs import calls_model
from backend.core.features.data_pipelines.rows import RunContext, StepError
from backend.core.features.data_pipelines.steps.generator import GeneratorStepSettings, generator_key, run_generator


def _real_dataset(store: DatasetStore, rows: int = 600) -> str:
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, rows)
    lines = ["id,x,y,plan"] + [
        f"u{i},{x[i]:.4f},{2 * x[i] + rng.normal(0, 0.1):.4f},{'pro' if x[i] > 0 else 'basic'}" for i in range(rows)
    ]
    writer = store.writer("real.csv", "default")
    writer.write(("\n".join(lines) + "\n").encode())
    return str(writer.finish()["id"])


def _ctx(ctx: RunContext, dataset_id: str, **settings: Any) -> RunContext:
    document = default_document(GENERATOR_KINDS["tabular.fitted"])
    document["settings"].update({"dataset_id": dataset_id, "method": "gaussian_copula", **settings})
    entry = {"name": "like-real", "revision": 1, "document": document, "latest_dataset_id": None}
    return dataclasses.replace(ctx, generators={generator_key("dg_1", 0): entry})


def test_a_build_learns_from_the_whole_table_and_keeps_the_fit_in_its_metrics(store: DatasetStore) -> None:
    ctx = _ctx(context(store), _real_dataset(store))
    result = run_generator("gen", GeneratorStepSettings(generator_id="dg_1", rows=200), [], ctx)
    assert len(result.rows) == 200 and {r.variant for r in result.rows} == {"synthetic"}
    assert set(result.rows[0].fields) == {"x", "y", "plan"}  # the id column is skipped
    fitted = result.metrics["generation"]["fitted"]  # type: ignore[index]
    assert fitted["train_rows"] == 600 and fitted["skipped"].keys() == {"id"} and fitted["method"] == "gaussian_copula"


def test_a_preview_stays_small_and_a_column_lookup_fits_nothing(store: DatasetStore) -> None:
    dataset_id = _real_dataset(store)
    preview = _ctx(context(store, sample_rows=500), dataset_id, method="tvae", epochs=300)
    result = run_generator("gen", GeneratorStepSettings(generator_id="dg_1", rows=1000), [], preview)
    assert len(result.rows) <= DEFAULT_PREVIEW_ROWS
    assert result.metrics["generation"]["fitted"]["epochs"] < 300  # type: ignore[index]
    lookup = dataclasses.replace(_ctx(context(store, sample_rows=50), dataset_id, method="tvae"), columns_only=True)
    columns = run_generator("gen", GeneratorStepSettings(generator_id="dg_1"), [], lookup)
    assert list(columns.rows[0].fields) == ["x", "y", "plan"] and "generation" not in (columns.metrics or {})


def test_a_missing_dataset_or_column_is_reported_on_the_step(store: DatasetStore) -> None:
    with pytest.raises(StepError):
        run_generator("gen", GeneratorStepSettings(generator_id="dg_1"), [], _ctx(context(store), "nodataset00"))
    with pytest.raises(StepError) as caught:
        run_generator(
            "gen",
            GeneratorStepSettings(generator_id="dg_1"),
            [],
            _ctx(context(store), _real_dataset(store), columns=["nope"]),
        )
    assert caught.value.field == "generator_id"


def test_a_fitting_generator_gets_the_longer_preview_time_limit() -> None:
    document = default_document(GENERATOR_KINDS["tabular.fitted"])
    plain = default_document(GENERATOR_KINDS["tabular.classification"])
    assert calls_model({"a@0": {"document": document}}) and not calls_model({"b@0": {"document": plain}})
