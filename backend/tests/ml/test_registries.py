import pytest

from backend.core.engines.ml.backends import BACKENDS, backend_for
from backend.core.engines.ml.modalities import MODALITIES, get_modality
from backend.core.engines.ml.registry import Registry, UnknownEntryError
from backend.core.engines.ml.tasks import TASKS, get_task, task_for_objective
from backend.core.platform.first_party import provided


def test_registry_resolves_string_entries_lazily_and_rejects_duplicates():
    reg: Registry[object] = Registry("thing")
    reg.register("p", "os.path:join")
    assert reg.get("p").__name__ == "join"
    with pytest.raises(ValueError, match="already registered"):
        reg.register("p", 1)
    with pytest.raises(UnknownEntryError, match="registered: p"):
        reg.get("nope")


def test_text_is_the_default_modality_and_every_modality_is_built():
    text = get_modality()
    assert text.name == "text" and text.available
    assert text.comparison_metric == "perplexity"
    assert all(get_modality(name).available for name in MODALITIES)
    with pytest.raises(ValueError, match="does not support"):
        get_modality("image_text").require("load_model")


def test_tasks_and_backends_line_up():
    assert get_task().name == "language_modeling"
    assert task_for_objective("masked").name == "masked_language_modeling"
    assert backend_for("text", "language_modeling").name == "hf-transformers"
    with pytest.raises(ValueError, match="No backend"):
        backend_for("text", "forecasting")
    for name in BACKENDS:
        for task in BACKENDS.get(name).tasks:
            assert task in TASKS


def test_optimization_and_text_evaluation_no_longer_import_each_other():
    import ast
    from pathlib import Path

    import backend.core.engines.ml as ml

    root = Path(ml.__file__).parent
    for rel, forbidden in (
        ("optimization/optimize.py", "modalities.text"),
        ("modalities/text/evaluate.py", "optimization"),
    ):
        tree = ast.parse((root / rel).read_text())
        mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert not any(forbidden in m for m in mods), rel


def test_training_catalog_offers_modalities_from_the_registry():
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    training = next(s for s in stage_catalog() if s["id"] == "training")
    field = next(f for f in training["fields"] if f["key"] == "modality")
    assert field["default"] == "text"
    options = {o["value"]: o for o in field["options"]}
    assert not options["text"].get("disabled") and not options["image"].get("disabled")
    missing = {name for name, _, _ in provided("modality") if name not in MODALITIES}  # first-party plugins not here
    assert set(options) == set(MODALITIES) | missing
    # recordings with texts and pictures with boxes can be featurized but have no trainer of their own yet (D24 phase 3)
    # (they are the audio and vision plugins': disabled here either way)
    assert {name for name, o in options.items() if o.get("disabled")} - {"audio_text", "image_annotation"} == missing - {
        "audio_text", "image_annotation"}


def test_load_dataset_picks_the_modality_that_accepts_the_path(tmp_path):
    from backend.core.engines.ml.modalities.data import DataError, load_dataset

    csv = tmp_path / "t.csv"
    csv.write_text("a,b,y\n1,2,0\n2,3,1\n3,4,0\n4,5,1\n")
    x, _y, spec = load_dataset(csv, "", "auto", [None, 2])
    assert spec.kind == "tabular" and x.shape == (4, 2)
    with pytest.raises(DataError, match="not found or not supported"):
        load_dataset(tmp_path / "missing.csv", "", "auto", [None, 2])
    with pytest.raises(DataError, match=r"\[B, C, H, W\]"):
        load_dataset(tmp_path, "", "auto", [None, 2])


def test_graph_backend_registers_from_model_studio_and_tasks_are_checked():
    import backend.core.engines.model_studio  # noqa: F401  (registers "torch-graph")
    from backend.core.engines.ml.tasks import check_task

    assert backend_for("image", "classification").name == "torch-graph"
    check_task("text", "")
    check_task("tabular", "regression")
    with pytest.raises(ValueError, match="not available for text data"):
        check_task("text", "classification")
    with pytest.raises(UnknownEntryError):
        check_task("text", "nope")
