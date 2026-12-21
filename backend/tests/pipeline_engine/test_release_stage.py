"""D22 §4.7: a Release step registers the upstream model, and a run_if gate decides whether it runs."""

from __future__ import annotations

from typing import Any

import pytest

from backend.common.enums import NodeType
from backend.common.job_models import ReleaseJob
from backend.core.engines.runs.models import Pipeline, PipelineEdge, PipelineNode
from backend.core.features.registry.store import RegistryNotFoundError
from backend.core.features.stages.release import ReleaseHandler
from backend.core.pipeline.engine.artifact_resolver import resolve_job_inputs
from backend.core.pipeline.engine.job_builder import build_job
from backend.core.pipeline.engine.stage_catalog import stage_catalog


class _Registry:
    def __init__(self, existing: bool) -> None:
        self.existing, self.created, self.added = existing, [], []

    async def get_model(self, project: str, name: str) -> dict[str, Any]:
        if not self.existing:
            raise RegistryNotFoundError(name)
        return {"name": name}

    async def create_model(self, *args: Any) -> dict[str, Any]:
        self.created.append(args)
        return {}

    async def add_version(self, project: str, name: str, uri: str, **kw: Any) -> dict[str, Any]:
        self.added.append((project, name, uri, kw))
        return {"version": 3, "stage": kw["stage"]}


def _job(**config: Any) -> ReleaseJob:
    job = build_job("release", {"model_path": "/m/a", "model_name": "lm", **config})
    assert isinstance(job, ReleaseJob)
    job.metadata.update(project_id="proj", run_number=7, input_nodes={"config.model_path": "train"})
    return job


@pytest.mark.asyncio
async def test_a_release_adds_a_version_linked_to_the_producing_step() -> None:
    registry = _Registry(existing=False)
    result = await ReleaseHandler(registry).execute(_job())  # type: ignore[arg-type]
    assert result["version"] == 3 and result["released_model"] == "/m/a" and "lm v3 in staging" == result["summary"]
    assert registry.created[0][:3] == ("proj", "lm", "language_model")
    project, name, uri, kw = registry.added[0]
    assert (project, name, uri, kw["node_id"], kw["stage"]) == ("proj", "lm", "/m/a", "train", "staging")
    assert "run #7" in kw["description"]

    existing = _Registry(existing=True)
    await ReleaseHandler(existing).execute(_job(stage=""))  # type: ignore[arg-type]
    assert existing.created == [] and existing.added[0][3]["stage"] is None


@pytest.mark.asyncio
async def test_a_release_without_a_model_or_name_fails_clearly() -> None:
    for bad, message in (({"model_path": ""}, "needs a model"), ({"model_name": ""}, "registered model name")):
        with pytest.raises(ValueError, match=message):
            await ReleaseHandler(_Registry(True)).execute(_job(**bad))  # type: ignore[arg-type]


def test_the_release_takes_the_upstream_model_and_remembers_which_step_made_it() -> None:
    job = build_job("release", {"model_name": "lm"})
    assert isinstance(job, ReleaseJob)
    p = Pipeline(name="p")
    train = PipelineNode(id="train", name="Train", type=NodeType.MODEL_TRAINING, job=None)
    p.add_node(train)
    p.add_node(PipelineNode(id="rel", name="Release", type=NodeType.RELEASE, job=job))
    p.add_edge(PipelineEdge(source="train", target="rel"))
    train.metadata["output"] = {"model_path": "/m/trained"}
    resolve_job_inputs(job, p, "rel")
    assert job.config.model_path == "/m/trained" and job.metadata["input_nodes"]["config.model_path"] == "train"


def test_the_stage_is_in_the_catalog() -> None:
    stage = next(s for s in stage_catalog() if s["id"] == "release")
    assert [f["key"] for f in stage["fields"]] == ["model_path", "model_name", "stage"]
