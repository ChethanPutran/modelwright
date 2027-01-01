"""The fitted tabular generator (D25 phase 4a): a Gaussian copula and a TVAE learned from a real table keep its column
types, shapes and relations, skip ids and free text, are reproducible by seed, stop on request and name the field of a
bad setting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from modelwright_datagen.fitted_table import PREVIEW_EPOCHS, PREVIEW_TRAIN_ROWS
from modelwright_datagen.tabular_synthesis import plan_columns

from backend.core.engines.data_generation import GENERATOR_KINDS, GenerationContext, default_document, generate, parse
from backend.core.engines.data_generation.fidelity import compare
from backend.core.engines.data_generation.records import GeneratorError


def _real(n: int = 2000, seed: int = 0) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    x = rng.normal(5, 2, n)
    plan = rng.choice(["basic", "pro", "team"], n, p=[0.6, 0.3, 0.1])
    frame = pd.DataFrame(
        {
            "id": [f"user-{i}" for i in range(n)],
            "note": [f"a long free text note about customer number {i} and their account history" for i in range(n)],
            "x": x,
            "y": 2 * x + rng.normal(0, 0.5, n),
            "age": rng.integers(18, 80, n),
            "plan": plan,
            "churn": (x + (plan == "pro") > 5.5).astype(int),
        }
    )
    frame.loc[rng.random(n) < 0.1, "x"] = np.nan  # some missing values
    return [
        {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()}
        for row in frame.to_dict("records")
    ]


def _run(
    rows: int = 500, seed: int = 3, ctx_changes: dict[str, Any] | None = None, chain: bool = False, **settings: Any
) -> Any:
    document = default_document(GENERATOR_KINDS["tabular.fitted"])
    document["settings"].update({"dataset_id": "ds_real", **settings})
    document["seed"] = seed
    if not chain:
        document["verifiers"] = []  # the kind alone: the default chain would drop the rows with missing values
    ctx = GenerationContext(seed=seed, reference_rows={"ds_real": _real()}, **(ctx_changes or {}))
    return generate(parse(document), rows, ctx), ctx


@pytest.mark.parametrize("method", ["gaussian_copula", "tvae"])
def test_rows_keep_the_real_tables_types_shapes_and_relations(method: str) -> None:
    result, ctx = _run(rows=1500, method=method, epochs=30)
    synthetic = pd.DataFrame([r.fields for r in result.records])
    real = pd.DataFrame(_real())
    fitted = ctx.metrics["fitted"]
    assert fitted["method"] == method and fitted["columns"] == ["x", "y", "age", "plan", "churn"]
    assert fitted["skipped"].keys() == {"id", "note"}
    assert list(synthetic.columns) == fitted["columns"]
    assert synthetic["age"].map(type).eq(int).all() and synthetic["age"].between(18, 79).all()
    assert set(synthetic["plan"]) <= {"basic", "pro", "team"} and set(synthetic["churn"]) <= {0, 1}
    assert abs(synthetic["x"].mean() - 5) < 0.5 and 0.05 < synthetic["x"].isna().mean() < 0.15  # missing share kept
    metrics = compare(real.drop(columns=["id", "note"]), synthetic, fitted["columns"], seed=0)
    assert metrics["score"] > 0.85
    kept = synthetic.dropna()
    assert kept["x"].corr(kept["y"]) > 0.8  # the x-y relation survives


def test_the_default_chain_drops_rows_with_missing_values_and_counts_them() -> None:
    result, _ = _run(rows=1000, chain=True)
    assert result.generated == 1000 and 50 < result.dropped["validity:missing_value"] < 150
    assert len(result.records) == 1000 - result.dropped["validity:missing_value"] - result.dropped.get(
        "dedup:duplicate", 0
    )


@pytest.mark.parametrize("method", ["gaussian_copula", "tvae", "ctgan"])
def test_the_same_seed_gives_the_same_rows_and_another_seed_other_rows(method: str) -> None:
    first, _ = _run(rows=100, seed=5, method=method, epochs=5)
    again, _ = _run(rows=100, seed=5, method=method, epochs=5)
    other, _ = _run(rows=100, seed=6, method=method, epochs=5)
    # Torch's threads can differ in the last decimals between two trainings (ISS-0617).
    assert [r.fields for r in again.records] == [pytest.approx(r.fields, abs=1e-4) for r in first.records]
    assert [r.fields for r in first.records] != [r.fields for r in other.records]


def test_ctgan_learns_each_categorys_values_including_a_rare_category() -> None:
    """A value whose modes depend on the category (0, 10 and 20; the last in 5% of rows): training-by-sampling makes
    the generator learn each category's mode, the rare one included."""
    rng = np.random.default_rng(0)
    group = rng.choice(["a", "b", "rare"], 1000, p=[0.6, 0.35, 0.05])
    centre = np.select([group == "a", group == "b"], [0.0, 10.0], 20.0)
    real = [{"group": g, "value": float(v)} for g, v in zip(group, centre + rng.normal(0, 1, 1000), strict=True)]
    document = default_document(GENERATOR_KINDS["tabular.fitted"])
    document["settings"].update({"dataset_id": "r", "method": "ctgan", "epochs": 150, "batch_size": 100})
    document["verifiers"] = []
    ctx = GenerationContext(seed=1, reference_rows={"r": real})
    synthetic = pd.DataFrame([r.fields for r in generate(parse(document), 1000, ctx).records])
    shares = synthetic["group"].value_counts(normalize=True)
    means = synthetic.groupby("group")["value"].mean()
    assert abs(shares["a"] - 0.6) < 0.06 and abs(shares["b"] - 0.35) < 0.06 and 0.02 < shares["rare"] < 0.1
    assert abs(means["a"]) < 1.5 and abs(means["b"] - 10) < 1.5 and abs(means["rare"] - 20) < 1.5
    fitted = ctx.metrics["fitted"]
    assert fitted["method"] == "ctgan" and fitted["epochs"] == 150 and fitted["device"] in {"cpu", "cuda"}
    assert {"loss", "discriminator_loss"} <= fitted.keys()


def test_ctgan_learns_a_table_without_categories() -> None:
    result, ctx = _run(rows=50, method="ctgan", epochs=3, columns=["x", "y"])
    assert len(result.records) == 50 and ctx.metrics["fitted"]["columns"] == ["x", "y"]
    assert all(isinstance(r.fields["y"], float) for r in result.records)


def test_a_preview_learns_from_fewer_rows_and_epochs_and_reports_progress() -> None:
    steps: list[tuple[float, str]] = []
    result, ctx = _run(
        rows=20, method="tvae", epochs=200, ctx_changes={"preview": True, "progress": lambda f, m: steps.append((f, m))}
    )
    fitted = ctx.metrics["fitted"]
    assert fitted["epochs"] == PREVIEW_EPOCHS and fitted["train_rows"] <= PREVIEW_TRAIN_ROWS and len(result.records) > 0
    assert steps[0][0] < steps[-1][0] == 1.0 and "epoch" in steps[1][1]


def test_pause_and_stop_are_honoured_while_fitting() -> None:
    class Stopped(Exception):
        pass

    calls = []

    def checkpoint() -> None:
        calls.append(1)
        if len(calls) > 3:
            raise Stopped

    with pytest.raises(Stopped):
        _run(rows=50, method="tvae", epochs=200, ctx_changes={"checkpoint": checkpoint})
    assert len(calls) == 4  # stopped within an epoch of the request, not after 200


@pytest.mark.parametrize(
    ("settings", "reference", "field"),
    [
        ({"dataset_id": ""}, True, "settings.dataset_id"),
        ({"dataset_id": "other"}, True, "settings.dataset_id"),
        ({"columns": ["nope"]}, True, "settings.columns"),
        ({"columns": ["id", "note"]}, True, "settings.columns"),
        ({}, "few", "dataset_id"),
    ],
)
def test_bad_settings_and_tables_name_the_field(settings: dict[str, Any], reference: Any, field: str) -> None:
    document = default_document(GENERATOR_KINDS["tabular.fitted"])
    document["settings"].update({"dataset_id": "ds_real", **settings})
    rows = _real()[:5] if reference == "few" else _real()
    with pytest.raises(GeneratorError) as caught:
        generate(parse(document), 10, GenerationContext(seed=0, reference_rows={"ds_real": rows}))
    assert caught.value.field == field


def test_column_planning_skips_ids_and_text_and_treats_few_whole_numbers_as_categories() -> None:
    frame = pd.DataFrame(_real())
    usable, skipped = plan_columns(frame, list(frame.columns))
    assert usable == ["x", "y", "age", "plan", "churn"] and set(skipped) == {"id", "note"}
    from modelwright_datagen.tabular_synthesis import TableCodec

    kinds = {p.name: p.kind for p in TableCodec.fit(frame, usable).plans}
    assert kinds == {"x": "numeric", "y": "numeric", "age": "numeric", "plan": "categorical", "churn": "categorical"}
