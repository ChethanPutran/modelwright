"""Re-run, delete and the stop/busy-store fixes of ISS-0256, ISS-0257 and ISS-0221."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from backend.api.routes import pipeline as pipeline_routes
from backend.api.routes import run_actions
from backend.common.enums import NodeType
from backend.core.engines.runs.models import NodeConfig, Pipeline, PipelineEdge, PipelineNode
from backend.core.pipeline.engine import rerun
from backend.core.pipeline.engine.executor import PipelineExecutor
from backend.core.pipeline.engine.orchestrator import (
    ExecutionContext,
    PipelineOrchestrator,
    RunNotActiveError,
    RunStillActiveError,
)
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.database.base import create_engine
from backend.dependencies import controller as controller_deps

RUN = "00000000-0000-0000-0000-0000000000a1"


def _step(
    node_id: str, type_: str, status: str, deps: list[str], out: Path | None = None, **settings: Any
) -> dict[str, Any]:
    return {
        "node_id": node_id,
        "name": node_id.title(),
        "type": type_,
        "status": status,
        "depends_on": deps,
        "settings": settings,
        "outputs": {"output_path": str(out)} if out else {},
        "summary": f"{node_id} summary",
    }


def _snapshot(tmp_path: Path, train_status: str = "failed") -> dict[str, Any]:
    prep = tmp_path / "prep"
    prep.mkdir(exist_ok=True)
    out = tmp_path / "model"
    out.mkdir(exist_ok=True)
    return {
        "execution_id": RUN,
        "pipeline_name": "retina",
        "pipeline_id": None,
        "project_id": "default",
        "run_number": 3,
        "status": "failed",
        "started_at": "2026-12-18T10:00:00+00:00",
        "ended_at": "2026-12-18T10:05:00+00:00",
        "steps": [
            _step("prep", "data_processing", "completed", [], prep, lowercase=True),
            _step("train", "model_training", train_status, ["prep"], out, seed=7, num_epochs=3),
            _step("eval", "model_evaluation", "pending", ["train"]),
        ],
    }


def _document(snapshot: dict[str, Any], tmp_path: Path, **kwargs: Any) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "overrides": {},
        "deterministic": False,
        "reuse_completed_steps": True,
        "resume_node": None,
        "resume_dir": None,
        "path_exists": lambda p: Path(p).exists(),
    }
    return rerun.rerun_document(snapshot, **{**defaults, **kwargs})


def _nodes(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {n["id"]: n for n in document["nodes"]}


def test_a_retry_reuses_the_finished_steps_and_runs_the_rest_again(tmp_path: Path) -> None:
    nodes = _nodes(_document(_snapshot(tmp_path), tmp_path))
    assert rerun.REUSED_KEY in nodes["prep"]["metadata"]
    assert nodes["prep"]["metadata"][rerun.REUSED_KEY]["outputs"] == {"output_path": str(tmp_path / "prep")}
    assert "metadata" not in nodes["train"] and "metadata" not in nodes["eval"]
    assert nodes["train"]["type"] == "training" and nodes["train"]["config"]["seed"] == 7


def test_a_step_whose_output_is_gone_runs_again_with_everything_after_it(tmp_path: Path) -> None:
    snapshot = _snapshot(tmp_path)
    (tmp_path / "prep").rmdir()
    nodes = _nodes(_document(snapshot, tmp_path))
    assert all("metadata" not in n for n in nodes.values())


def test_overrides_change_that_step_and_what_follows_it(tmp_path: Path) -> None:
    document = _document(_snapshot(tmp_path, "completed"), tmp_path, overrides={"train": {"batch_size": 32}})
    nodes = _nodes(document)
    assert nodes["train"]["config"]["batch_size"] == 32 and nodes["train"]["config"]["seed"] == 7
    assert rerun.REUSED_KEY in nodes["prep"]["metadata"] and "metadata" not in nodes["eval"]


def test_a_deterministic_rerun_pins_the_recorded_seed_and_runs_every_step(tmp_path: Path) -> None:
    snapshot = _snapshot(tmp_path, "completed")
    snapshot["steps"][1]["settings"]["seed"] = 1234
    document = _document(
        snapshot, tmp_path, deterministic=True, reuse_completed_steps=False, overrides={"train": {"seed": 5}}
    )
    nodes = _nodes(document)
    assert nodes["train"]["config"]["seed"] == 1234
    assert all("metadata" not in n for n in nodes.values())


def test_resume_continues_the_training_step_from_its_output_folder(tmp_path: Path) -> None:
    out = str(tmp_path / "model")
    nodes = _nodes(_document(_snapshot(tmp_path), tmp_path, resume_node="train", resume_dir=out))
    assert nodes["train"]["config"]["resume_from"] == out
    assert rerun.REUSED_KEY in nodes["prep"]["metadata"]


def test_only_a_training_step_can_resume(tmp_path: Path) -> None:
    with pytest.raises(rerun.RerunError):
        _document(_snapshot(tmp_path), tmp_path, resume_node="eval", resume_dir="/x")
    with pytest.raises(rerun.RerunError):
        _document(_snapshot(tmp_path), tmp_path, overrides={"nope": {}})


@pytest.mark.asyncio
async def test_the_executor_does_not_run_a_reused_step_and_wires_its_outputs(tmp_path: Path) -> None:
    ran: list[str] = []

    async def handler(job: Any) -> dict[str, Any]:
        ran.append(job.node_id)
        return {"node_id": job.node_id}

    class State:
        async def save_state(self, execution_id: Any, pipeline: Any) -> None:
            return None

    executor = PipelineExecutor(state_manager=State())
    for node_type in (NodeType.DATA_PROCESSING, NodeType.MODEL_TRAINING):
        executor.register_node_handler(node_type.value, handler)
    no_retry = NodeConfig(retry_policy={"max_retries": 0})
    pipeline = Pipeline(name="rerun")
    pipeline.add_node(
        PipelineNode(
            id="prep",
            type=NodeType.DATA_PROCESSING,
            config=no_retry,
            metadata={rerun.REUSED_KEY: {"execution_id": RUN, "outputs": {"output_path": "/p"}}},
        )
    )
    pipeline.add_node(PipelineNode(id="train", type=NodeType.MODEL_TRAINING, config=no_retry))
    pipeline.add_edge(PipelineEdge(source="prep", target="train"))

    summary = await executor.execute_pipeline(pipeline, uuid4(), {"cpu": 8, "memory": 32})

    assert summary["status"] == "completed" and ran == ["train"]
    assert pipeline.nodes["prep"].metadata["output"]["output_path"] == "/p"


# ------------------------------------------------------------------ delete and finished-run controls


async def _orchestrator(tmp_path: Path) -> tuple[PipelineOrchestrator, RunStore]:
    store = RunStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    await store.start()
    orchestrator = PipelineOrchestrator()
    orchestrator.run_store = store
    return orchestrator, store


@pytest.mark.asyncio
async def test_a_finished_run_is_deleted_a_running_one_is_not_and_pause_says_why(tmp_path: Path) -> None:
    orchestrator, store = await _orchestrator(tmp_path)
    try:
        snapshot = _snapshot(tmp_path)
        await store.save(snapshot)
        with pytest.raises(RunNotActiveError, match="failed; nothing to pause"):
            await orchestrator.control_execution(UUID(RUN), "pause")
        with pytest.raises(RunNotActiveError):
            await orchestrator.control_node(UUID(RUN), "train", "stop")

        running = ExecutionContext(uuid4(), Pipeline(name="live"), None, orchestrator_priority(), _now())
        running.status = "running"
        orchestrator.active_executions[running.execution_id] = running
        with pytest.raises(RunStillActiveError):
            await orchestrator.delete_execution(running.execution_id)

        deleted = await orchestrator.delete_execution(UUID(RUN))
        assert deleted["execution_id"] == RUN
        assert await store.get(RUN) is None
        with pytest.raises(KeyError):
            await orchestrator.delete_execution(UUID(RUN))
    finally:
        await store.close()


def orchestrator_priority() -> Any:
    from backend.common.enums import JobPriority

    return JobPriority.NORMAL


def _now() -> Any:
    from datetime import UTC, datetime

    return datetime.now(UTC)


class _Controller:
    """What the run-action routes use of the pipeline controller."""

    def __init__(self, orchestrator: PipelineOrchestrator) -> None:
        self.orchestrator = orchestrator
        self.started: list[dict[str, Any]] = []

    async def execute_pipeline_definition(self, **kwargs: Any) -> dict[str, Any]:
        self.started.append(kwargs)
        return {"execution_id": str(uuid4()), "job_id": str(uuid4()), "status": "started"}


@pytest.fixture
def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    store = RunStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    loop = asyncio.new_event_loop()
    loop.run_until_complete(store.start())
    loop.run_until_complete(store.save(_snapshot(tmp_path)))
    orchestrator = PipelineOrchestrator()
    orchestrator.run_store = store
    controller = _Controller(orchestrator)
    monkeypatch.setattr(controller_deps, "get_orchestrator", lambda: orchestrator)
    monkeypatch.setattr(run_actions.settings, "RUNTIME_PATH", tmp_path)

    class Registry:
        class store:
            @staticmethod
            async def versions_by_uri(project: str, uri: str) -> list[Any]:
                return [{"name": "kept"}] if uri.endswith("model") else []

    app = FastAPI()
    app.include_router(run_actions.router, prefix="/api/v1")
    app.include_router(pipeline_routes.router, prefix="/api/v1")
    app.dependency_overrides[pipeline_routes.get_pipeline_controller] = lambda: controller
    app.dependency_overrides[run_actions.get_pipeline_controller] = lambda: controller
    app.dependency_overrides[run_actions.get_run_store] = lambda: store
    app.dependency_overrides[run_actions.get_model_registry] = lambda: Registry()
    with TestClient(app) as client:
        yield client, controller, store, loop
    loop.run_until_complete(store.close())
    loop.close()


def test_the_rerun_route_starts_a_new_run_with_the_reused_steps_marked(api: Any, tmp_path: Path) -> None:
    client, controller, _store, _loop = api
    res = client.post(f"/api/v1/pipelines/executions/{RUN}/rerun", json={"overrides": {}, "deterministic": True})
    assert res.status_code == 200, res.text
    started = controller.started[0]
    assert started["rerun_of"] == RUN and started["deterministic"] is True
    nodes = _nodes(started["pipeline_json"])
    assert rerun.REUSED_KEY in nodes["prep"]["metadata"] and nodes["train"]["config"]["seed"] == 7


def test_rerun_of_an_unknown_checkpoint_or_step_is_refused(api: Any) -> None:
    client, _controller, _store, _loop = api
    body = {"resume_from": {"node_id": "train", "checkpoint_id": "ck_9"}}
    assert client.post(f"/api/v1/pipelines/executions/{RUN}/rerun", json=body).status_code == 404
    assert client.post(f"/api/v1/pipelines/executions/{RUN}/rerun", json={"overrides": {"x": {}}}).status_code == 422


def test_delete_removes_the_run_and_the_files_only_it_made_and_keeps_registered_models(
    api: Any, tmp_path: Path
) -> None:
    client, _controller, store, loop = api
    res = client.delete(f"/api/v1/pipelines/executions/{RUN}")
    assert res.status_code == 200, res.text
    assert res.json()["removed_artifacts"] == [str(tmp_path / "prep")]
    assert not (tmp_path / "prep").exists() and (tmp_path / "model").exists()  # the model is a registered version
    assert loop.run_until_complete(store.get(RUN)) is None
    assert client.delete(f"/api/v1/pipelines/executions/{RUN}").status_code == 404


def test_pause_of_a_finished_run_is_a_409_not_a_not_found(api: Any) -> None:
    client, _controller, _store, _loop = api
    res = client.post(f"/api/v1/pipelines/executions/{RUN}/pause")
    assert res.status_code == 409 and "nothing to pause" in res.json()["detail"]


# ------------------------------------------------------------------ busy store (ISS-0221)


@pytest.mark.asyncio
async def test_sqlite_engines_use_wal_and_a_busy_timeout(tmp_path: Path) -> None:
    engine = create_engine(f"sqlite+aiosqlite:///{tmp_path / 'x.db'}")
    try:
        async with engine.connect() as conn:
            assert (await conn.execute(text("PRAGMA journal_mode"))).scalar() == "wal"
            assert (await conn.execute(text("PRAGMA busy_timeout"))).scalar() == 30_000
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_the_comment_store_waits_for_a_busy_database_like_the_others(tmp_path: Path) -> None:
    from backend.core.features.collaboration.store import CollaborationStore

    store = CollaborationStore(f"sqlite+aiosqlite:///{tmp_path / 'x.db'}")  # ISS-0682
    try:
        async with store._engine.connect() as conn:
            assert (await conn.execute(text("PRAGMA busy_timeout"))).scalar() == 30_000
    finally:
        await store.close()


def test_a_busy_identity_store_answers_503_not_a_false_403(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.core.tenancy.identity import auth

    class Busy:
        async def project_role(self, principal: Any, project_id: str) -> str:
            raise OperationalError("SELECT", {}, Exception("database is locked"))

    async def anyone(_token: str | None) -> Any:
        return auth.ENV_ADMIN

    monkeypatch.setattr(auth, "authenticate", anyone)
    monkeypatch.setattr(auth, "get_identity_store", lambda: Busy())
    app = FastAPI()
    app.add_middleware(auth.TokenAuthMiddleware, prefix="/api/v1")

    @app.get("/api/v1/thing")
    async def thing() -> dict[str, bool]:
        return {"ok": True}

    res = TestClient(app).get("/api/v1/thing", headers={"X-Project-Id": "p"})
    assert res.status_code == 503 and res.headers["retry-after"] == "2"


def test_a_rerun_does_not_reuse_the_output_folder_the_first_run_recorded(tmp_path: Path) -> None:
    snapshot = _snapshot(tmp_path)
    snapshot["steps"][1]["settings"]["output_model_path"] = str(tmp_path / "model")
    assert "output_model_path" not in _nodes(_document(snapshot, tmp_path))["train"]["config"]
    snapshot["definition"] = {"nodes": [{"id": "train", "config": {"output_model_path": "/mine"}}], "edges": []}
    assert _nodes(_document(snapshot, tmp_path))["train"]["config"]["output_model_path"] == "/mine"


def test_resume_reads_the_folder_from_the_checkpoint_not_from_the_step_outputs() -> None:
    assert rerun.checkpoint_output_dir({"uri": "/v/m/abc/checkpoint.pt"}) == "/v/m/abc"
    assert rerun.checkpoint_output_dir({"uri": "/v/m/abc/checkpoints/checkpoint-20"}) == "/v/m/abc"
