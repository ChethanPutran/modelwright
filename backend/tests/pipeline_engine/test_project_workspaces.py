"""Projects as workspaces: statistics and model containers only show the current project's (ISS-0057)."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.common.enums import JobStatus
from backend.common.job_models import DeploymentJob, TrainingJob
from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator


def _job(cls: type, project: str, status: JobStatus) -> Any:
    job = cls()
    job.metadata = {"project_id": project}
    job.status = status
    return job


@pytest.mark.asyncio
async def test_statistics_count_only_the_projects_jobs_of_the_stage() -> None:
    orchestrator = PipelineOrchestrator.__new__(PipelineOrchestrator)  # no workers or stores needed
    jobs = [
        _job(TrainingJob, "vision", JobStatus.COMPLETED),
        _job(TrainingJob, "vision", JobStatus.RUNNING),
        _job(TrainingJob, "default", JobStatus.FAILED),
        _job(DeploymentJob, "vision", JobStatus.FAILED),
    ]
    orchestrator._jobs = {j.job_id: j for j in jobs}

    vision_training = await orchestrator.get_statistics(job_type="training", project_id="vision")
    assert (vision_training["total_jobs"], vision_training["completed_jobs"], vision_training["in_progress_jobs"]) == (
        2,
        1,
        1,
    )
    assert vision_training["failed_jobs"] == 0
    everything_in_vision = await orchestrator.get_statistics(project_id="vision")
    assert everything_in_vision["total_jobs"] == 3 and everything_in_vision["failed_jobs"] == 1
    assert (await orchestrator.get_statistics(project_id="default"))["total_jobs"] == 1


def test_model_containers_are_listed_and_removed_only_in_their_project(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.api.routes import deployment as routes
    from backend.core.features.deployment import deployer as deployer_module
    from backend.dependencies import controller as deps

    containers = [{"deployment_id": "job-a"}, {"deployment_id": "job-b"}, {"deployment_id": None}]
    removed: list[str] = []

    class _Deployer:
        def list_deployments(self) -> list[dict[str, Any]]:
            return containers

        def remove(self, deployment_id: str, remove_image: bool = False) -> dict[str, Any]:
            removed.append(deployment_id)
            return {"removed": [deployment_id]}

    class _Orchestrator:
        async def job_record(self, job_id: str) -> dict[str, Any] | None:
            return {"job-a": {"project_id": "vision"}, "job-b": {"project_id": "default"}}.get(job_id)

    monkeypatch.setattr(deployer_module, "get_deployer", lambda: _Deployer())
    monkeypatch.setattr(deps, "get_orchestrator", lambda: _Orchestrator())
    project = {"id": "vision"}
    monkeypatch.setattr(routes, "current_project", lambda request: project["id"])
    app = FastAPI()
    app.include_router(routes.router)
    client = TestClient(app)

    assert client.get("/deployment/containers").json()["containers"] == [{"deployment_id": "job-a"}]
    assert client.delete("/deployment/containers/job-b").status_code == 404
    assert client.delete("/deployment/containers/job-a").status_code == 200
    project["id"] = "default"  # containers with no job record stay in the shared default project
    assert client.get("/deployment/containers").json()["containers"] == [
        {"deployment_id": "job-b"},
        {"deployment_id": None},
    ]
    assert client.delete("/deployment/containers/never-existed").status_code == 404  # ISS-0266
    assert removed == ["job-a"]
