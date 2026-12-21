import pytest

from backend.core.engines.ml.backends import BACKENDS, backend_for
from backend.core.engines.ml.modalities import MODALITIES, get_modality
from backend.core.engines.ml.registry import Registry, UnknownEntryError
from backend.core.engines.ml.tasks import TASKS, get_task, task_for_objective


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
        get_modality("video").require("load_model")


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
    assert set(options) == set(MODALITIES)
    # only image and caption data has a trainer (D24 phase 3); the others can be featurized but has no trainer yet (D24 phase 3)
    assert {name for name, o in options.items() if o.get("disabled")} == {"video_text", "audio_text", "image_annotation"}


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


def test_graph_and_point_cloud_modalities_featurize_tiny_data(tmp_path):
    import json

    import numpy as np
    import pandas as pd

    from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
    from backend.core.engines.ml.modalities.graph.modality import read_graph

    graphs = tmp_path / "graphs"
    for label, edges in (("ring", [[i, (i + 1) % 6] for i in range(6)]), ("star", [[0, i] for i in range(1, 6)])):
        for n in range(2):
            (graphs / label).mkdir(parents=True, exist_ok=True)
            payload = {"edges": edges + ([[1, 1]] if n else []), "x": [[float(i), 1.0] for i in range(6)]}
            (graphs / label / f"{n}.json").write_text(json.dumps(payload))
    (tmp_path / "list.edges").write_text("# a path\n0 1\n1 2\n")
    assert read_graph(tmp_path / "list.edges")[:2][0] == 3
    assert read_graph(graphs / "ring" / "1.json")[0] == 6  # a self loop is dropped
    graph = get_modality("graph").require("featurize")
    cfg = FeaturizeConfig(modality="graph", radial_bins=4)
    stats = graph(str(graphs), tmp_path / "g_out", cfg)
    table = pd.read_csv(stats["output_path"])
    assert len(table) == 4 and set(table["label"]) == {"ring", "star"} and "x_mean_1" in table
    ring = table[table["label"] == "ring"].iloc[0]
    assert ring["n_edges"] == 6 and ring["deg_max"] == 2 and ring["components"] == 1

    rng = np.random.default_rng(0)
    clouds = tmp_path / "clouds"
    for label, scale in (("flat", (1.0, 1.0, 0.01)), ("tall", (0.1, 0.1, 1.0))):
        (clouds / label).mkdir(parents=True)
        for n in range(2):
            np.save(clouds / label / f"{n}.npy", rng.normal(size=(200, 3)) * scale)
    (clouds / "flat" / "t.xyz").write_text("x y z\n" + "\n".join(f"{a} {b} 0.0" for a, b in rng.normal(size=(30, 2))))
    cloud = get_modality("point_cloud").require("featurize")
    cfg = FeaturizeConfig(modality="point_cloud", n_points=64, seed=3)
    first = cloud(str(clouds), tmp_path / "c_out", cfg)
    again = cloud(str(clouds), tmp_path / "c_out2", cfg)
    a, b = pd.read_csv(first["output_path"]), pd.read_csv(again["output_path"])
    assert a.equals(b)  # the seed fixes the sampling
    flat, tall = a[a["label"] == "flat"], a[a["label"] == "tall"]
    assert flat["planarity"].mean() > tall["planarity"].mean() or flat["linearity"].mean() < tall["linearity"].mean()
    assert np.load(tmp_path / "c_out" / "clouds" / "flat" / "0.npy").shape == (64, 3)
    with pytest.raises(Exception, match="no point clouds"):
        cloud(str(clouds / "flat"), tmp_path / "x", cfg)
