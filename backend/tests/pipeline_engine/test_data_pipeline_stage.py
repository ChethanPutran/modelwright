"""D22 §7.1: a data pipeline is a canvas stage whose built dataset version feeds the steps after it."""

from __future__ import annotations

from typing import Any

import pytest

from backend.common.enums import NodeType
from backend.common.job_models import PreprocessingJob
from backend.controllers.pipeline_controller import PipelineController
from backend.core.engines.datasets.pipeline_build_config import DataPipelineBuildConfig
from backend.core.engines.runs.models import Pipeline, PipelineEdge, PipelineNode
from backend.core.features.workspace.store import DefinitionNotFoundError
from backend.core.pipeline.engine.artifact_resolver import resolve_job_inputs
from backend.core.pipeline.engine.job_builder import build_job
from backend.core.pipeline.engine.stage_catalog import stage_catalog, stage_palette


def test_the_stage_is_in_the_catalog_and_the_palette() -> None:
    stage = next(s for s in stage_catalog() if s["id"] == "data_pipeline")
    assert stage["fields"][0]["key"] == "pipeline_id" and stage["fields"][0]["optionsUrl"] == "/data-pipelines"
    assert stage["produces"][0]["kind"] == "clean_data"
    assert any(i["stage"] == "data_pipeline" for g in stage_palette() for i in g["items"])
    assert build_job("data_pipeline", {"pipeline_id": "dp1"}) is not None


def test_a_step_after_the_data_stage_reads_its_dataset_version() -> None:
    prep = PreprocessingJob()
    p = Pipeline(name="p")
    build = PipelineNode(id="data", name="data", type=NodeType.DATA_PIPELINE, job=None)
    p.add_node(build)
    p.add_node(PipelineNode(id="prep", name="prep", type=NodeType.DATA_PROCESSING, job=prep))
    p.add_edge(PipelineEdge(source="data", target="prep"))
    build.metadata["output"] = {"output_path": "/runtime/data/datasets/ds1/v2"}
    resolved = resolve_job_inputs(prep, p, "prep")
    assert resolved["config.input_path"] == "/runtime/data/datasets/ds1/v2"


class _Service:
    def __init__(self) -> None:
        self.asked: list[tuple[str, str, int]] = []

    async def build_config(self, project_id: str, pipeline_id: str, revision: int = 0) -> DataPipelineBuildConfig:
        self.asked.append((project_id, pipeline_id, revision))
        if pipeline_id == "gone":
            raise DefinitionNotFoundError(pipeline_id)
        return DataPipelineBuildConfig(
            pipeline_id=pipeline_id, pipeline_name="clean", revision=revision or 4, project_id=project_id, document={"nodes": []}
        )


@pytest.mark.asyncio
async def test_the_controller_fills_the_step_from_the_saved_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _Service()
    monkeypatch.setattr("backend.dependencies.data_pipelines.get_data_pipeline_service", lambda: service)
    controller = PipelineController.__new__(PipelineController)
    document: dict[str, Any] = {
        "nodes": [
            {"id": "d", "name": "Data", "type": "data_pipeline", "config": {"pipeline_id": "dp1"}, "job_id": "x"},
            {"id": "t", "name": "Train", "type": "training", "config": {}},
        ],
        "edges": [],
    }
    out = await controller._with_data_pipelines(document, "proj")
    step = out["nodes"][0]
    assert step["config"]["revision"] == 4 and step["config"]["project_id"] == "proj"
    assert step["config"]["document"] == {"nodes": []} and "job_id" not in step
    assert out["nodes"][1] == document["nodes"][1] and service.asked == [("proj", "dp1", 0)]
    job = build_job("data_pipeline", step["config"])
    assert job is not None and job.config.revision == 4  # type: ignore[attr-defined]

    pinned = {"nodes": [{"id": "d", "type": "data_pipeline", "config": {"pipeline_id": "dp1", "revision": 2}}]}
    out = await controller._with_data_pipelines(pinned, "proj")
    assert out["nodes"][0]["config"]["revision"] == 2 and service.asked[-1] == ("proj", "dp1", 2)

    plain = {"nodes": [{"id": "t", "type": "training", "config": {}}], "edges": []}
    assert await controller._with_data_pipelines(plain, "proj") is plain

    for bad, message in (({"pipeline_id": ""}, "needs a data pipeline"), ({"pipeline_id": "gone"}, "gone")):
        with pytest.raises(ValueError, match=message):
            await controller._with_data_pipelines(
                {"nodes": [{"id": "d", "name": "Data", "type": "data_pipeline", "config": bad}]}, "proj"
            )
