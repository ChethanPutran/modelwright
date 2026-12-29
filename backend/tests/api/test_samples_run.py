"""Every sample project works: its data pipeline builds a dataset, and its training pipeline runs through the real stage
handlers. Training is cut to a step or two; what a full run learns is not tested here."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from first_party_plugins import registered, use

from backend.core.engines.datasets.store import default_dataset_store
from backend.core.engines.model_studio.store import ModelGraphStore
from backend.core.features.data_pipelines import DataPipelineBuildConfig, build_dataset
from backend.core.features.samples import SAMPLES, SampleProjects
from backend.core.features.samples.catalog import Sample
from backend.core.features.workspace.store import DATA, TRAINING
from backend.core.pipeline.engine.artifact_resolver import resolve_job_inputs
from backend.core.pipeline.engine.handlers.registry import JOB_TYPE_TO_NODE_TYPE, build_node_handlers
from backend.core.pipeline.engine.job_builder import build_job
from backend.core.pipeline.engine.templates import MODALITY_LABELS
from backend.core.platform.config import settings
from backend.core.platform.first_party import provided

SHORT: dict[str, dict[str, Any]] = {
    "training": {"max_steps": 2, "num_epochs": 1, "batch_size": "8"},
    "finetuning": {"max_steps": 1, "batch_size": 2, "num_generations": 2, "max_new_tokens": 4},
    "evaluation": {"max_batches": 1},
}


# The modules with the samples of the plugins whose content came from the core (D27 step 3). The vision plugin's is not
# here: it needs a pretrained model from the Hub.
PLUGIN_SAMPLES = {"modelwright-graph": "content", "modelwright-timeseries": "content", "modelwright-audio": "samples",
                  "modelwright-video": "samples", "modelwright-generative": "samples", "modelwright-llm": "samples"}  # fmt: skip


def _plugin_samples() -> list[Any]:
    found = []
    for package, module in PLUGIN_SAMPLES.items():
        use(package)
        samples = import_module(f"{package.replace('-', '_')}.{module}").SAMPLES
        found += [pytest.param(package, s, id=s.id) for s in samples]
    return found


class Recorder:
    """Stands in for the project and saved-pipeline stores: keeps what the sample creates."""

    def __init__(self) -> None:
        self.saved: dict[str, dict[str, Any]] = {}

    async def create_project(self, name: str, description: str | None, creator: str) -> dict[str, Any]:
        return {"id": "default", "name": name}

    async def delete_project(self, project_id: str) -> None: ...

    async def create_definition(
        self, project_id: str, name: str, document: dict[str, Any], actor: Any, kind: str = TRAINING
    ) -> dict[str, Any]:
        self.saved[kind] = document
        return {"id": kind}


def _graphs() -> ModelGraphStore:
    return ModelGraphStore(Path(settings.MODEL_STORAGE_PATH) / "graphs")


@pytest.fixture(autouse=True)
def _leave_the_shared_stores_as_they_were() -> Iterator[None]:
    """Other tests of this process read the same stores, so what a sample adds is deleted again."""
    datasets, graphs = default_dataset_store(), _graphs()
    before = {d["id"] for d in datasets.list()} | {g["id"] for g in graphs.list()}
    yield
    for store in (datasets, graphs):
        for item in store.list():
            if item["id"] not in before:
                store.delete(item["id"])


def _created(sample: Sample) -> dict[str, dict[str, Any]]:
    recorder = Recorder()
    service = SampleProjects(recorder, default_dataset_store(), _graphs(), recorder)
    asyncio.run(service.instantiate(sample.id, "u1", {}))
    return recorder.saved


async def _run(document: dict[str, Any]) -> dict[str, Any]:
    """Run the steps in order, each on the outputs of those before it; returns the last step's result."""
    order = [n["id"] for n in document["nodes"]]
    nodes = {n["id"]: SimpleNamespace(name=n["name"], type=None, metadata={}) for n in document["nodes"]}
    pipeline = SimpleNamespace(nodes=nodes, get_dependencies=lambda n: order[: order.index(n)][-1:])
    handlers = build_node_handlers()
    result: dict[str, Any] = {}
    for node in document["nodes"]:
        stage, own = node["type"], node["settings"]
        build_job(stage, own, node["name"])  # the sample's own values are within the step's limits
        job = build_job(stage, {**own, **{k: v for k, v in SHORT.get(stage, {}).items() if k in own}}, node["name"])
        assert job is not None
        job.metadata["project_id"] = "default"
        nodes[node["id"]].type = SimpleNamespace(value=JOB_TYPE_TO_NODE_TYPE.get(stage, "data_processing"))
        resolve_job_inputs(job, pipeline, node["id"])  # type: ignore[arg-type]
        result = await handlers[nodes[node["id"]].type.value].execute(job)
        nodes[node["id"]].metadata["output"] = result
    return result


@pytest.mark.parametrize("sample", SAMPLES, ids=lambda s: s.id)
def test_a_sample_pipeline_runs_to_its_end(sample: Sample) -> None:
    document = _created(sample)[TRAINING]
    result = asyncio.run(_run(document))
    assert result, document["nodes"][-1]["type"]


@pytest.mark.parametrize(("package", "sample"), _plugin_samples())
def test_a_plugins_sample_pipeline_runs_to_its_end(package: str, sample: Sample) -> None:
    # The sample of a clip with its sound trains the video plugin's tokenizer.
    with registered(package), registered("modelwright-video"):
        document = _created(sample)[TRAINING]
        assert asyncio.run(_run(document)), document["nodes"][-1]["type"]


@pytest.mark.parametrize("sample", [s for s in SAMPLES if s.data_steps], ids=lambda s: s.id)
def test_a_samples_data_pipeline_builds_a_dataset(sample: Sample) -> None:
    document = _created(sample)[DATA]
    config = DataPipelineBuildConfig(
        pipeline_id="dp_1", pipeline_name=sample.title, revision=1, project_id="default", document=document
    )
    built = build_dataset(
        config,
        execution_id="ex-1",
        datasets=default_dataset_store(),
        control=lambda: None,
        report=lambda p, m, metrics=None: None,
    )
    assert Path(built["output_path"]).exists()


def test_samples_have_their_own_ids_and_cover_the_kinds_of_data() -> None:
    assert len({s.id for s in SAMPLES}) == len(SAMPLES)
    built_in = {"vision", "tabular", "text", "image_text", "multimodal"}
    modalities = {s.modality for s in SAMPLES}
    # plugins installed where the tests run (CI installs every first-party one) add samples of their own modalities
    from_plugins = set(MODALITY_LABELS) | {entry for entry, _, _ in provided("modality")}
    assert built_in <= modalities and modalities - built_in <= from_plugins, modalities - built_in
