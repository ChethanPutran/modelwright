"""Removing deployments and batch jobs, failed deployments on screen, the version after a rollout (ISS-0261..0267)."""

from __future__ import annotations

import asyncio
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.core.features.deployment.deployments import Deployments

from .test_ship_monitoring import DEPLOYMENTS, _wait_current, env
from .test_ship_monitoring import _register as _register_env
from .test_ship_routes import BATCH_ID, DEPLOY_ID, FAKE_DEPLOYER, OTHER_HEADERS, _register, client, trained

__all__ = ["client", "env", "trained"]  # fixtures shared with the other ship tests

DEP = "/api/v1/deployment/deployments"


@pytest.fixture
def removals(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, bool]]:
    """What the fake deployer was asked to remove: (deployment id, remove_image)."""
    calls: list[tuple[str, bool]] = []

    def remove(deployment_id: str, remove_image: bool = False) -> dict[str, Any]:
        calls.append((deployment_id, remove_image))
        return {"deployment_id": deployment_id, "removed_containers": ["c0", "c1"] if len(calls) == 1 else []}

    monkeypatch.setattr(FAKE_DEPLOYER, "remove", remove, raising=False)
    return calls


def test_remove_deletes_the_row_frees_the_model_version_and_is_idempotent(
    client: TestClient, trained: dict[str, Path], removals: list[tuple[str, bool]]
) -> None:
    _register(client, trained["model"])
    assert client.delete("/api/v1/models/colours").status_code == 409  # deployed
    assert client.delete(f"{DEP}/{DEPLOY_ID}", headers=OTHER_HEADERS).status_code == 404

    first = client.delete(f"{DEP}/{DEPLOY_ID}", params={"remove_image": "true"})
    assert first.status_code == 200 and first.json()["removed_containers"] == ["c0", "c1"]
    assert removals == [(DEPLOY_ID, True)]
    assert client.get(DEP).json() == [] and client.get(f"{DEP}/{DEPLOY_ID}").status_code == 404

    again = client.delete(f"{DEP}/{DEPLOY_ID}")  # a second Remove answers the same, nothing left to remove
    assert again.status_code == 200 and again.json()["deleted"] is True and again.json()["removed_containers"] == []
    assert client.delete(f"{DEP}/{'0' * 8}-0000-4000-8000-{'0' * 12}").status_code == 404
    assert client.delete(f"{DEP}/{DEPLOY_ID}", headers=OTHER_HEADERS).status_code == 404

    assert client.delete("/api/v1/models/colours").status_code == 204  # no longer blocked by the removed deployment


def test_a_failed_deployment_shows_its_reason_and_can_be_dismissed(
    client: TestClient, trained: dict[str, Path], removals: list[tuple[str, bool]]
) -> None:
    from backend.dependencies import ship

    failed_id = "77777777-7777-4777-8777-777777777777"
    run = {
        "execution_id": "run-failed",
        "pipeline_name": "Ship it",
        "status": "failed",
        "started_at": "2026-12-19T10:00:00+00:00",
        "project_id": "vision",
        "run_number": 9,
        "steps": [
            {
                "node_id": "deploy",
                "name": "Deploy",
                "type": "model_deployment",
                "status": "failed",
                "job_id": failed_id,
                "error": "Port 47777 is already in use",
                "settings": {"model_path": str(trained["model"])},
            }
        ],
    }
    store = client.app.dependency_overrides[ship.get_run_store]()  # type: ignore[attr-defined]
    assert client.portal is not None
    client.portal.call(store.save, run)

    rows = {d["deployment_id"]: d for d in client.get(DEP).json()}
    assert rows[failed_id]["status"] == "failed" and rows[failed_id]["error"] == "Port 47777 is already in use"
    assert rows[DEPLOY_ID]["error"] is None
    assert client.get(f"{DEP}/{failed_id}").json()["summary"]["error"] == "Port 47777 is already in use"

    assert client.delete(f"{DEP}/{failed_id}").status_code == 200
    assert failed_id not in {d["deployment_id"] for d in client.get(DEP).json()}
    assert client.delete(f"{DEP}/{failed_id}").status_code == 200


def test_batch_jobs_are_deleted_once_finished_and_the_job_stays_in_the_run(
    client: TestClient, trained: dict[str, Path]
) -> None:
    assert client.delete(f"/api/v1/batch-inference/jobs/{BATCH_ID}", headers=OTHER_HEADERS).status_code == 404
    # A job can be renamed (ISS-0266): the list and the summary show the name; an empty or foreign one is refused.
    url = f"/api/v1/batch-inference/jobs/{BATCH_ID}"
    assert client.patch(url, json={"name": "  March   rescoring "}, headers=OTHER_HEADERS).status_code == 404
    assert client.patch(url, json={"name": "   "}).status_code == 400
    assert client.patch(url, json={"name": ""}).status_code == 422
    renamed = client.patch(url, json={"name": "  March   rescoring "})
    assert renamed.status_code == 200 and renamed.json()["name"] == "March rescoring"
    assert [i["name"] for i in client.get("/api/v1/batch-inference/jobs").json()["items"]] == ["March rescoring"]
    assert client.get(f"{url}/summary").json()["name"] == "March rescoring"
    assert client.delete(f"/api/v1/batch-inference/jobs/{BATCH_ID}").status_code == 204
    assert client.get("/api/v1/batch-inference/jobs").json()["items"] == []
    assert client.get(f"/api/v1/batch-inference/jobs/{BATCH_ID}/summary").status_code == 404
    assert client.delete(f"/api/v1/batch-inference/jobs/{BATCH_ID}").status_code == 204  # idempotent
    assert client.delete("/api/v1/batch-inference/jobs/not-a-job").status_code == 404


def test_artifacts_say_which_stage_fields_they_fit_and_whether_the_step_made_them() -> None:
    from backend.api.routes.pipeline import _with_stage_kinds

    model = _with_stage_kinds({"category": "model", "kind": "model_path", "step_type": "model_training"})
    assert {"model", "finetuned_model", "optimized_model"} <= set(model["stage_kinds"]) and model["produced"] is True
    data = _with_stage_kinds({"category": "data", "kind": "output_path", "step_type": "data_processing"})
    assert {"clean_data", "raw_data"} <= set(data["stage_kinds"]) and data["produced"] is True
    for step_type in ("model_deployment", "batch_inference"):  # these only pass the model through
        assert (
            _with_stage_kinds({"category": "model", "kind": "model_path", "step_type": step_type})["produced"] is False
        )


def test_a_model_artifact_says_its_kind_so_a_batch_job_shows_the_settings_that_apply(tmp_path: Path) -> None:
    """ISS-0677: the batch job form asked language-model settings of every model, and pipeline settings it dropped."""
    from backend.api.routes.pipeline import _with_stage_kinds
    from backend.core.engines.ml.inference.config import BatchInferenceConfig
    from backend.core.engines.ml.runtime import graph_runtime
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    graph, text = tmp_path / "graph", tmp_path / "text"
    for folder in (graph, text):
        folder.mkdir()
    for name in (graph_runtime.SPEC_FILE, graph_runtime.MODEL_FILE):
        (graph / name).write_text("{}", encoding="utf-8")

    def kind(uri: str, category: str = "model") -> Any:
        return _with_stage_kinds({"category": category, "kind": "model_path", "uri": uri}).get("model_kind")

    assert kind(str(graph)) == "graph" and kind(str(text)) == "language_model"
    assert kind("s3://bucket/model") is None and kind(str(tmp_path / "gone")) is None and kind(str(graph), "data") is None

    stage = next(s for s in stage_catalog() if s["id"] == "batch_inference")
    fields = {f["key"]: f for f in [*stage["fields"], *stage["advancedFields"]]}
    assert fields["top_k"]["modelKinds"] == ["graph"] and fields["temperature"]["modelKinds"] == ["language_model"]
    assert not any("previous" in fields[k]["jobHelperText"] for k in ("model_path", "dataset_path"))
    # What a job of its own would drop is exactly what the catalog marks as a pipeline setting.
    assert {k for k in fields if k not in BatchInferenceConfig.model_fields} == {k for k, f in fields.items() if f.get("pipelineOnly")}


def test_the_removed_deployment_ends_its_rollout_and_a_finished_rollout_changes_the_served_version(
    env: dict[str, Any],
) -> None:
    from backend.dependencies import ship

    client, portal, stores = env["client"], env["portal"], env["stores"]
    _register_env(env)
    plan = {
        "candidate_version": 2,
        "strategy": "canary",
        "stages": [{"percent": 10, "soak_minutes": 0}, {"percent": 100, "soak_minutes": 0}],
    }

    def service() -> Deployments:
        return Deployments(
            stores["runs"],
            stores["registry"],
            completed_rollout=partial(ship._completed_rollout, stores["rollouts"]),
            end_rollout=partial(ship._end_rollout, stores["rollouts"]),
        )

    started = client.post(f"{DEPLOYMENTS}/latest/rollouts", json=plan)
    rollout_id = started.json()["summary"]["rollout_id"]
    _wait_current(client, rollout_id)
    summary = portal.call(service().summary, "vision", DEPLOY_ID)
    assert summary["model_version"] == 1  # a running rollout has not changed what is served

    portal.call(partial(ship._end_rollout, stores["rollouts"]), DEPLOY_ID)  # what Remove does first
    assert client.get(f"/api/v1/rollouts/{rollout_id}").json()["summary"]["status"] == "rolled_back"
    assert portal.call(stores["rollouts"].active, DEPLOY_ID) == []

    done = client.post(f"{DEPLOYMENTS}/latest/rollouts", json=plan)
    second = done.json()["summary"]["rollout_id"]
    _wait_current(client, second)
    assert client.post(f"/api/v1/rollouts/{second}/promote").json()["summary"]["candidate_percent"] == 100
    assert client.post(f"/api/v1/rollouts/{second}/promote").json()["summary"]["status"] == "completed"

    summary = portal.call(service().summary, "vision", DEPLOY_ID)
    assert summary["model_version"] == 2 and summary["model_name"] == "colours"
    assert portal.call(service()._candidate, "vision", summary) is None  # v2 is what runs: no 'Roll out v2'
    again = client.post(f"{DEPLOYMENTS}/latest/rollouts", json={**plan, "candidate_version": 2})
    assert again.status_code == 400 and "already the deployed version" in again.json()["detail"]


def test_job_status_falls_back_to_the_run_step_for_a_job_that_failed_before_its_handler() -> None:
    from backend.controllers.base_controller import BaseController

    job_id = "88888888-8888-4888-8888-888888888888"

    class Steps:
        def __init__(self, step: dict[str, Any] | None) -> None:
            self.step = step

        async def steps(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            assert kwargs["job_id"] == job_id
            return [self.step] if self.step else []

    class Orchestrator:
        def __init__(self, job: Any, step: dict[str, Any] | None) -> None:
            self.job, self.run_store = job, Steps(step)

        def get_job(self, _: Any) -> Any:
            return self.job

        def redact_job(self, _: Any, data: dict[str, Any]) -> dict[str, Any]:
            return data

    class Job:
        status = "pending"
        execution_id = None

        def model_dump(self, mode: str = "json") -> dict[str, Any]:
            return {"job_id": job_id, "status": "pending", "error": None, "job_type": "deployment"}

    failed = {"status": "failed", "error": "Input path is outside INPUT_PATH_ROOTS", "type": "model_deployment"}
    stuck = asyncio.run(BaseController(Orchestrator(Job(), failed)).get_job_status(job_id))  # type: ignore[arg-type]
    assert stuck is not None and stuck["status"] == "failed" and "INPUT_PATH_ROOTS" in stuck["error"]
    evicted = asyncio.run(BaseController(Orchestrator(None, failed)).get_job_status(job_id))  # type: ignore[arg-type]
    assert evicted is not None and evicted["status"] == "failed" and evicted["job_type"] == "model_deployment"
    running = asyncio.run(
        BaseController(Orchestrator(Job(), {"status": "running"})).get_job_status(job_id)  # type: ignore[arg-type]
    )
    assert running is not None and running["status"] == "pending"
    assert asyncio.run(BaseController(Orchestrator(None, None)).get_job_status(job_id)) is None  # type: ignore[arg-type]


class _FakeImages:
    """The deployment's image and candidate under the current name, and an older candidate under the pre-rename one."""

    def __init__(self) -> None:
        self.removed: list[str] = []
        self.tags = {
            "modelwright/model-333333333333": ["latest", "v3"],
            "llm-platform/model-333333333333": ["v2"],
        }

    def list(self, name: str) -> list[Any]:
        return [type("I", (), {"tags": [f"{name}:{t}" for t in self.tags.get(name, [])]})()]

    def remove(self, tag: str, force: bool = False) -> None:
        self.removed.append(tag)


def test_removing_with_the_image_removes_the_candidate_tags_too(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.core.engines.ml.serving import deploy

    images = _FakeImages()
    client = type(
        "C",
        (),
        {
            "containers": type("K", (), {"list": lambda self, **kw: []})(),
            "networks": type("N", (), {"get": lambda self, name: type("X", (), {"remove": lambda s: None})()})(),
            "images": images,
        },
    )()
    monkeypatch.setattr(deploy, "_client", lambda: client)
    deploy.undeploy(DEPLOY_ID, remove_image=True)
    assert images.removed == [
        "modelwright/model-333333333333:latest",
        "modelwright/model-333333333333:v3",
        "llm-platform/model-333333333333:v2",
    ]
