"""Generator kinds, verifiers and the generator document (D25 phase 1): reproducible by seed, drops counted by reason,
errors that name the field, pause/stop through the checkpoint."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from backend.core.engines.data_generation import (
    GENERATOR_KINDS,
    GeneratedRecord,
    GenerationContext,
    GeneratorError,
    default_document,
    generate,
    parse,
)
from backend.core.engines.data_generation.verifiers.checks import (
    BalanceSettings,
    DedupSettings,
    ValiditySettings,
    check_balance,
    check_dedup,
    check_validity,
)

# Kinds that call a model are tested with a fake client in test_llm.py; kinds that learn from a table, with one in
# test_fitted_table.py.
AVAILABLE = [
    kind for kind in GENERATOR_KINDS.values() if kind.available and not kind.calls_model and kind.reference is None
]


def _run(kind_id: str, rows: int, seed: int, work_dir: Path, **settings: object) -> list[dict]:
    document = default_document(GENERATOR_KINDS[kind_id])
    document["settings"].update(settings)
    document["seed"] = seed
    result = generate(parse(document), rows, GenerationContext(seed=seed, work_dir=work_dir))
    return [record.fields for record in result.records]


@pytest.mark.parametrize("kind", AVAILABLE, ids=lambda k: k.id)
def test_each_kind_is_reproducible_by_seed(kind, tmp_path):
    first = _run(kind.id, 40, 7, tmp_path / "a")
    again = _run(kind.id, 40, 7, tmp_path / "b")
    other = _run(kind.id, 40, 8, tmp_path / "c")
    assert first and first == again
    assert first != other


def test_classification_has_the_asked_columns_and_classes(tmp_path):
    rows = _run("tabular.classification", 300, 1, tmp_path, n_features=5, n_informative=3, n_classes=3)
    assert set(rows[0]) == {"f0", "f1", "f2", "f3", "f4", "label"}
    assert {row["label"] for row in rows} == {0, 1, 2}


def test_schema_columns_follow_their_distribution(tmp_path):
    columns = [
        {"name": "age", "distribution": "integer", "a": 18, "b": 20, "values": []},
        {"name": "plan", "distribution": "category", "a": 0, "b": 1, "values": ["a", "b"]},
        {"name": "flag", "distribution": "boolean", "a": 1.0, "b": 1, "values": []},
    ]
    rows = _run("tabular.schema", 200, 3, tmp_path, columns=columns)
    assert {row["age"] for row in rows} <= {18, 19, 20}
    assert {row["plan"] for row in rows} == {"a", "b"}
    assert all(row["flag"] is True for row in rows)


def test_time_series_rows_are_split_into_series_of_the_length(tmp_path):
    rows = _run("timeseries.components", 250, 1, tmp_path, length=100)
    assert [row["series_id"] for row in rows[::100]] == ["s0", "s1", "s2"]
    assert rows[99]["t"] == 99 and rows[100]["t"] == 0


def test_shapes_write_a_labelled_png_per_row(tmp_path):
    document = default_document(GENERATOR_KINDS["image.shapes"])
    document["settings"]["image_size"] = 32
    result = generate(parse(document), 12, GenerationContext(seed=0, work_dir=tmp_path))
    for record in result.records:
        assert record.image is not None and record.image.parent.name == record.fields["label"]
        with Image.open(record.image) as img:
            assert img.size == (32, 32)


def test_templates_fill_slots_and_take_labels(tmp_path):
    rows = _run(
        "text.template",
        30,
        0,
        tmp_path,
        templates=["pos: I love {thing}", "neg: I hate {thing}"],
        slots=[{"name": "thing", "values": ["tea"]}],
    )
    assert {(row["label"], row["text"]) for row in rows} == {("pos", "I love tea"), ("neg", "I hate tea")}


def test_bad_settings_name_the_field():
    document = default_document(GENERATOR_KINDS["tabular.classification"])
    document["settings"]["n_classes"] = 1
    with pytest.raises(GeneratorError) as caught:
        parse(document)
    assert caught.value.field == "settings.n_classes"
    document = default_document(GENERATOR_KINDS["text.template"])
    document["settings"]["templates"] = ["hello {nobody}"]
    with pytest.raises(GeneratorError, match="undefined slot"):
        parse(document)


def test_unavailable_kinds_and_misplaced_verifiers_are_refused(monkeypatch: pytest.MonkeyPatch):
    document = default_document(GENERATOR_KINDS["tabular.classification"])
    unbuilt = replace(GENERATOR_KINDS["image.diffusion"], generate=None, disabled_note="needs diffusers")
    monkeypatch.setitem(GENERATOR_KINDS, "image.diffusion", unbuilt)  # as without the diffusion extra
    with pytest.raises(GeneratorError, match="not available"):
        parse({**document, "kind": "image.diffusion", "modality": "image"})
    with pytest.raises(GeneratorError) as caught:
        parse({**document, "verifiers": [{"id": "nope", "settings": {}}]})
    assert caught.value.field == "verifiers.0"
    with pytest.raises(GeneratorError, match="needs images"):
        parse({**document, "output": {**document["output"], "format": "image_folder"}})


def test_rows_outside_the_limits_are_refused():
    parsed = parse(default_document(GENERATOR_KINDS["tabular.regression"]))
    with pytest.raises(GeneratorError) as caught:
        generate(parsed, 0, GenerationContext(seed=0))
    assert caught.value.field == "rows"


def test_verifiers_count_drops_by_reason():
    records = [
        GeneratedRecord({"text": "ok text", "label": "a"}),
        GeneratedRecord({"text": "ok text", "label": "a"}),
        GeneratedRecord({"text": "", "label": "b"}),
        GeneratedRecord({"text": "x", "label": "b"}),
        GeneratedRecord({"text": "fine", "value": float("inf")}),
    ]
    ctx = GenerationContext(seed=0)
    valid = check_validity(records, ValiditySettings(min_text_length=2), ctx)
    assert valid.dropped == {"missing_value": 1, "text_length": 1, "non_finite": 1}
    unique = check_dedup(valid.kept, DedupSettings(), ctx)
    assert unique.dropped == {"duplicate": 1} and len(unique.kept) == 1


def test_balance_caps_the_largest_class():
    records = [GeneratedRecord({"label": "a"}) for _ in range(80)] + [
        GeneratedRecord({"label": "b"}) for _ in range(20)
    ]
    result = check_balance(records, BalanceSettings(max_class_share=0.6), GenerationContext(seed=0))
    assert result.metrics["label_counts"] == {"a": 30, "b": 20}
    assert result.dropped == {"class_cap": 50}
    with pytest.raises(GeneratorError):
        check_balance(records, BalanceSettings(max_class_share=0.3), GenerationContext(seed=0))


def test_a_stop_in_the_checkpoint_stops_the_run():
    class Stopped(Exception):
        pass

    calls = 0

    def checkpoint() -> None:
        nonlocal calls
        calls += 1
        if calls > 2:
            raise Stopped

    parsed = parse(default_document(GENERATOR_KINDS["timeseries.components"]))
    with pytest.raises(Stopped):
        generate(parsed, 5_000, GenerationContext(seed=0, checkpoint=checkpoint))
