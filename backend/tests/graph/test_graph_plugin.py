"""The ``modelwright-graph`` plugin: its data type, components, content, and what the platform says without it."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from statistics import mean
from typing import Any

import pytest
from first_party_plugins import registered, use, without_plugin_entries
from model_studio.test_component_packs import test_pack_component_matches_pytorch as check_component

from backend.api.schemas.workspace import GuidedProject, GuidedProjectStarted
from backend.core.engines.datasets.store import DatasetStore
from backend.core.engines.ml.modalities import get_modality
from backend.core.engines.ml.modalities.data import labelled_records
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.runtime.records import CorpusError
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.store import ModelGraphStore
from backend.core.engines.model_studio.validator import analyze, report
from backend.core.features.samples import SampleProjects
from backend.core.features.samples.guides import guided_projects
from backend.core.features.samples.starters import starter
from backend.core.pipeline.engine.job_builder import build_job
from backend.core.pipeline.engine.stage_catalog import stage_catalog

use("modelwright-graph")
from modelwright_graph import data_grids
from modelwright_graph.modality import read_graph
from modelwright_graph.templates import node_classifier

HINT = "install or enable the Graph networks plugin on the Plugins screen"
CASES = [
    (
        "pack.gnn.GraphAttention@1",
        {"in_features": 6, "head_features": 3, "heads": 2},
        {"x": ("float32", ["B", 7, 6]), "adj": ("float32", ["B", 7, 7])},
        [3, 7, 6],
    ),
    (
        "pack.gnn.GraphIsomorphism@1",
        {"in_features": 6, "out_features": 5},
        {"x": ("float32", ["B", 7, 6]), "adj": ("float32", ["B", 7, 7])},
        [3, 7, 5],
    ),
    (
        "pack.gnn.GraphTransformerLayer@1",
        {"dim": 6, "heads": 2, "hidden": 9, "max_hops": 3},
        {"x": ("float32", ["B", 7, 6]), "adj": ("float32", ["B", 7, 7]), "mask": ("float32", ["B", 7])},
        [3, 7, 6],
    ),
    (
        "pack.gnn.GraphReadout@1",
        {"mode": "sum"},
        {"x": ("float32", ["B", 7, 6]), "mask": ("float32", ["B", 7])},
        [3, 6],
    ),
]


@pytest.fixture
def plugin() -> Iterator[None]:
    with registered("modelwright-graph"):
        yield


class Recorder:
    def __init__(self) -> None:
        self.saved: dict[str, Any] = {}

    async def create_project(self, name: str, description: str | None, creator: str) -> dict[str, Any]:
        return {"id": "p-graph", "name": name}

    async def delete_project(self, project_id: str) -> None: ...


@pytest.mark.parametrize(("op", "params", "inputs", "shape"), CASES, ids=[c[0] for c in CASES])
def test_a_component_matches_pytorch(
    plugin: None, op: str, params: dict[str, Any], inputs: Any, shape: list[int]
) -> None:
    check_component(op, params, inputs, shape)


def _graph_folder(tmp_path: Path) -> Path:
    graphs = tmp_path / "graphs"
    for label, edges in (("ring", [[i, (i + 1) % 6] for i in range(6)]), ("star", [[0, i] for i in range(1, 6)])):
        for n in range(2):
            (graphs / label).mkdir(parents=True, exist_ok=True)
            payload = {"edges": edges + ([[1, 1]] if n else []), "x": [[float(i), 1.0] for i in range(6)]}
            (graphs / label / f"{n}.json").write_text(json.dumps(payload))
    return graphs


def test_graphs_become_a_table_of_descriptors_or_records(plugin: None, tmp_path: Path) -> None:
    import pandas as pd

    graphs = _graph_folder(tmp_path)
    (tmp_path / "list.edges").write_text("# a path\n0 1\n1 2\n")
    assert read_graph(tmp_path / "list.edges")[:2][0] == 3
    assert read_graph(graphs / "ring" / "1.json")[0] == 6  # a self loop is dropped
    stats = get_modality("graph").require("featurize")(
        str(graphs), tmp_path / "g_out", FeaturizeConfig(modality="graph", radial_bins=4)
    )
    table = pd.read_csv(stats["output_path"])
    assert len(table) == 4 and set(table["label"]) == {"ring", "star"} and "x_mean_1" in table
    ring = table[table["label"] == "ring"].iloc[0]
    assert ring["n_edges"] == 6 and ring["deg_max"] == 2 and ring["components"] == 1
    records = labelled_records(graphs, "label")
    assert len(records) == 4 and set(records[0]) == {"x", "edges", "label"}


def test_lights_out_trains_on_every_place_and_its_grids_need_the_links(plugin: None, tmp_path: Path) -> None:
    [guide] = [g for g in guided_projects() if g["id"] == "lights_out"]
    GuidedProject.model_validate(guide)
    recorder = Recorder()
    service = SampleProjects(recorder, DatasetStore(tmp_path / "d", 2**26), ModelGraphStore(tmp_path / "g"), recorder)  # type: ignore[arg-type]
    started = asyncio.run(service.start_guided("lights_out", "u1", {}))
    GuidedProjectStarted.model_validate(started)
    training = started["stages"]["training"]
    assert training["graph_task"] == "records" and "target_field=light" in training["program_options"]
    build_job("training", training, "Training")

    made = data_grids.grids_jsonl()[1]
    assert made == data_grids.grids_jsonl()[1]
    grids = [json.loads(line) for line in made.decode().splitlines()]
    assert len(grids) == data_grids.GRIDS
    places = [(tuple(row), light) for g in grids for row, light in zip(g["x"], g["light"], strict=True)]
    guess = mean(light == ("dark" if row[data_grids.FIELDS.index("broken")] else "light") for row, light in places)
    assert 0.72 < guess < 0.82  # what a place's own row can tell; the guide says 8 in 10
    distance = [
        max(data_grids.powered(len(g["x"]), g["edges"], {i for i, r in enumerate(g["x"]) if r[0]}, set()).values())
        for g in grids
    ]
    assert mean(d > 3 for d in distance) > 0.5  # beyond what the template's three rounds hear


def test_a_project_from_the_template_starts_with_the_plugin_s_sample(plugin: None) -> None:
    first = starter("graph_classifier")
    assert first.generate is not None and first.modality_label == "Graphs" and first.num_classes == 3


def test_without_the_plugin_the_platform_names_it(tmp_path: Path) -> None:
    package = ModelPackage.model_validate(node_classifier())
    with without_plugin_entries("component"), without_plugin_entries("modality"):
        errors = [d["message"] for d in report(analyze(package))["diagnostics"] if d["code"] == "E-STRUCT-007"]
        assert errors and all(HINT in e for e in errors), errors
        for stage in ("featurize", "training"):
            fields = next(s for s in stage_catalog() if s["id"] == stage)["fields"]
            options = next(f for f in fields if f["key"] == "modality")["options"]
            [option] = [o for o in options if o["value"] == "graph"]
            assert option["disabled"] and option["note"] == HINT
        with pytest.raises(ValueError, match=HINT):
            get_modality("graph")
        with pytest.raises(CorpusError, match=HINT):
            labelled_records(_graph_folder(tmp_path), "label")


def _rank(params: dict[str, Any], hooks: RunHooks) -> dict[str, Any]:
    """Runs in a new process: what ``analyze`` finds wrong with a graph there."""
    found = report(analyze(ModelPackage.model_validate(params)))["diagnostics"]
    return {"unknown": [d["message"] for d in found if d["code"] == "E-STRUCT-007"]}


_LOADED = ExitStack()


def _load_for_test() -> None:
    use("modelwright-graph")
    _LOADED.enter_context(registered("modelwright-graph"))  # as an installed plugin; the process ends with the run


def test_every_process_that_reads_a_graph_loads_the_plugins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from backend.core.engines.ml.training import distributed
    from backend.core.features.plugins import ensure_plugins_loaded
    from backend.core.features.stages import model_graph

    assert ensure_plugins_loaded in distributed.PROCESS_SETUP
    monkeypatch.setattr(distributed, "PROCESS_SETUP", [_load_for_test])
    config = distributed.DistributedConfig(distributed_strategy="ddp", num_processes=2, distributed_backend="gloo")
    assert distributed.launch(_rank, node_classifier(), config, RunHooks())["unknown"] == []

    loaded: list[bool] = []
    monkeypatch.setattr(model_graph, "ensure_plugins_loaded", lambda: loaded.append(True))
    job = build_job("model_graph", {"model_graph": "none"}, "Graph")
    with pytest.raises(Exception, match=r".+"):  # there is no such graph; the plugins were loaded before the look-up
        asyncio.run(model_graph.ModelGraphHandler().execute(job))  # type: ignore[arg-type]
    assert loaded == [True]
