"""ISS-0045: projects, project roles, and runs, graphs and datasets scoped to a project."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from backend.api import websocket as ws_routes
from backend.api.project_scope import job_in_project
from backend.api.routes import auth as auth_routes
from backend.api.routes import datasets as dataset_routes
from backend.api.routes import general as general_routes
from backend.api.routes import model_studio as studio_routes
from backend.api.routes import pipeline as pipeline_routes
from backend.api.routes import projects as project_routes
from backend.controllers.dataset_controller import DatasetController
from backend.core.engines.datasets.store import DatasetStore
from backend.core.engines.model_studio.store import ModelGraphStore
from backend.core.engines.model_studio.templates import get_template
from backend.core.features.workspace.store import reset_workspace_store
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.config import settings
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.dependencies import controller as controller_deps

GRAPH = (get_template("mlp_regressor") or {})["package"]


class FakeOrchestrator:
    """Two runs in two projects; what the pipeline routes need."""

    run_store = None  # the project list counts artifacts through it; none here

    runs = {
        "00000000-0000-0000-0000-00000000000a": "default",
        "00000000-0000-0000-0000-00000000000b": "p_other",
    }

    async def execution_project(self, execution_id: Any) -> str | None:
        return self.runs.get(str(execution_id))

    async def list_executions_with_history(
        self, limit: int = 20, project_id: str | None = None, offset: int = 0
    ) -> list[dict[str, Any]]:
        return [{"execution_id": k, "project_id": v} for k, v in self.runs.items() if v == project_id]

    jobs = {"00000000-0000-0000-0000-0000000000c1": "default", "00000000-0000-0000-0000-0000000000c2": "p_other"}
    outputs: dict[str, str] = {}  # run output path -> project

    async def get_execution_metrics(self, execution_id: Any, node_id: str | None = None) -> dict[str, Any]:
        return {}

    def job_project(self, job_id: Any) -> str | None:
        return self.jobs.get(str(job_id))

    def message_project(self, data: dict[str, Any]) -> str | None:
        return self.runs.get(str(data.get("execution_id")))

    async def path_projects(self, path: str) -> set[str]:
        return {p for out, p in self.outputs.items() if path == out or path.startswith(out + "/")}

    refused: list[tuple[str, str]] = []  # (reason, project) of each run refused before it started

    async def record_refused_run(
        self, pipeline_json: dict[str, Any], reason: str, project_id: str, pipeline_id: Any = None, origin: Any = None
    ) -> str:
        self.refused.append((reason, project_id))
        return "refused-run"


class FakeController:
    orchestrator = FakeOrchestrator()


def _app() -> FastAPI:
    app = FastAPI(dependencies=[Depends(job_in_project)])

    @app.get("/api/v1/training/jobs/{job_id}")
    async def training_job(job_id: str) -> dict[str, str]:
        return {"job_id": job_id}

    app.add_middleware(auth.TokenAuthMiddleware, prefix="/api/v1")
    for router in (
        auth_routes.router,
        project_routes.router,
        studio_routes.graphs_router,
        dataset_routes.router,
        pipeline_routes.router,
    ):
        app.include_router(router, prefix="/api/v1")
    app.include_router(ws_routes.router)
    app.include_router(general_routes.router, prefix="/api/v1")
    app.dependency_overrides[pipeline_routes.get_pipeline_controller] = FakeController
    return app


@pytest.fixture
def admin_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    asyncio.run(identity.reset_identity_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    value = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", auth.hash_token(value))
    monkeypatch.setattr(studio_routes._controller, "store", ModelGraphStore(tmp_path / "graphs"))
    monkeypatch.setattr(dataset_routes, "_controller", DatasetController(DatasetStore(tmp_path / "uploads", 2**20)))
    monkeypatch.setattr(controller_deps, "get_orchestrator", FakeOrchestrator)
    yield value
    asyncio.run(identity.reset_identity_store())
    # The project routes open the workspace store on this test's database; this app has no lifespan to drop it.
    asyncio.run(reset_workspace_store())


def _h(token: str, project: str | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {token}"}
    if project:
        headers["X-Project-Id"] = project
    return headers


def _user_token(client: TestClient, admin: dict[str, str], name: str, role: str) -> tuple[str, str]:
    user = client.post("/api/v1/auth/users", json={"name": name, "role": role}, headers=admin).json()
    token = client.post("/api/v1/auth/tokens", json={"name": "t", "user_id": user["id"]}, headers=admin).json()
    return user["id"], token["token"]


def test_project_roles_scope_graphs_and_datasets(admin_token: str) -> None:
    with TestClient(_app()) as client:
        admin = _h(admin_token)
        dana_id, dana = _user_token(client, admin, "dana", "developer")
        _, vic = _user_token(client, admin, "vic", "viewer")
        vic_id = client.get("/api/v1/auth/me", headers=_h(vic)).json()["user_id"]

        # A developer creates a project and becomes its admin; viewers may not create projects.
        assert client.post("/api/v1/projects", json={"name": "Vision"}, headers=_h(vic)).status_code == 403
        project = client.post("/api/v1/projects", json={"name": "Vision"}, headers=_h(dana)).json()
        pid = project["id"]
        assert project["role"] == "admin"
        assert client.post("/api/v1/projects", json={"name": "Vision"}, headers=_h(dana)).status_code == 400
        assert [p["id"] for p in client.get("/api/v1/projects", headers=_h(vic)).json()] == ["default"]
        templates = client.get("/api/v1/projects/templates", headers=_h(vic)).json()  # any signed-in role
        assert templates[0]["id"] == "empty"
        assert {p["id"] for p in client.get("/api/v1/projects", headers=admin).json()} == {"default", pid}

        # Outsiders cannot act in the project; members act with their project role.
        assert client.get("/api/v1/model-graphs", headers=_h(vic, pid)).status_code == 403
        assert client.get("/api/v1/model-graphs", headers=_h(dana, "p_000000000000")).status_code == 403
        candidates = client.get(f"/api/v1/projects/{pid}/candidates", headers=_h(dana)).json()
        assert vic_id in {c["id"] for c in candidates}
        client.put(f"/api/v1/projects/{pid}/members/{vic_id}", json={"role": "developer"}, headers=_h(dana))
        assert (
            client.put(
                f"/api/v1/projects/{pid}/members/{dana_id}", json={"role": "viewer"}, headers=_h(vic)
            ).status_code
            == 403
        )

        # vic is a platform viewer but a developer in the project: they can create graphs there, not in default.
        made = client.post("/api/v1/model-graphs", json={"package": GRAPH}, headers=_h(vic, pid))
        assert made.status_code == 201, made.text
        graph_id = made.json()["id"]
        assert client.post("/api/v1/model-graphs", json={"package": GRAPH}, headers=_h(vic)).status_code == 403

        # Graphs are listed and opened only in their project.
        assert [g["id"] for g in client.get("/api/v1/model-graphs", headers=_h(vic, pid)).json()] == [graph_id]
        assert client.get("/api/v1/model-graphs", headers=admin).json() == []
        assert client.get(f"/api/v1/model-graphs/{graph_id}", headers=admin).status_code == 404
        assert client.get(f"/api/v1/model-graphs/{graph_id}", headers=_h(admin_token, pid)).status_code == 200
        assert client.delete(f"/api/v1/model-graphs/{graph_id}", headers=_h(dana)).status_code == 404
        pipeline = {
            "nodes": [{"id": "t", "type": "training", "config": {"model_type": "graph", "model_graph": graph_id}}]
        }
        crossing = client.post("/api/v1/pipelines/execute", json={"config": {"pipeline_json": pipeline}}, headers=admin)
        assert crossing.status_code == 400 and "not in this project" in crossing.text

        # Datasets likewise.
        files = {"file": ("rows.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")}
        uploaded = client.post("/api/v1/datasets/upload", files=files, headers=_h(vic, pid)).json()
        assert uploaded["project_id"] == pid
        assert client.get("/api/v1/datasets", headers=admin).json() == []
        assert [d["id"] for d in client.get("/api/v1/datasets", headers=_h(dana, pid)).json()] == [uploaded["id"]]
        assert client.get(f"/api/v1/datasets/{uploaded['id']}/details", headers=admin).status_code == 404
        assert client.delete(f"/api/v1/datasets/{uploaded['id']}", headers=admin).status_code == 404

        # A project keeps an admin; the default project's roles are the platform roles.
        assert client.delete(f"/api/v1/projects/{pid}/members/{dana_id}", headers=_h(dana)).status_code == 400
        assert (
            client.put(f"/api/v1/projects/default/members/{vic_id}", json={"role": "admin"}, headers=admin).status_code
            == 400
        )
        assert client.delete(f"/api/v1/projects/{pid}/members/{vic_id}", headers=_h(dana)).status_code == 204
        assert client.delete(f"/api/v1/projects/{pid}/members/{vic_id}", headers=_h(dana)).status_code == 404
        assert client.get("/api/v1/model-graphs", headers=_h(vic, pid)).status_code == 403


def test_token_role_caps_project_roles(admin_token: str) -> None:
    with TestClient(_app()) as client:
        admin = _h(admin_token)
        _, dana = _user_token(client, admin, "dana", "developer")
        pid = client.post("/api/v1/projects", json={"name": "P"}, headers=_h(dana)).json()["id"]
        read_only = client.post("/api/v1/auth/tokens", json={"name": "ci", "role": "viewer"}, headers=_h(dana)).json()
        assert client.get("/api/v1/model-graphs", headers=_h(read_only["token"], pid)).status_code == 200
        created = client.post("/api/v1/model-graphs", json={"package": GRAPH}, headers=_h(read_only["token"], pid))
        assert created.status_code == 403


def test_runs_are_listed_and_opened_in_their_project(admin_token: str) -> None:
    with TestClient(_app()) as client:
        admin = _h(admin_token)
        in_default, in_other = FakeOrchestrator.runs
        listed = client.get("/api/v1/pipelines/executions", headers=admin).json()["executions"]
        assert [r["execution_id"] for r in listed] == [in_default]
        assert client.get(f"/api/v1/pipelines/executions/{in_default}/metrics", headers=admin).status_code == 200
        assert client.get(f"/api/v1/pipelines/executions/{in_other}/metrics", headers=admin).status_code == 404


def test_the_run_store_keeps_each_runs_project(tmp_path: Path) -> None:
    async def scenario() -> None:
        store = RunStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
        await store.start()
        await store.save({"execution_id": "r1", "pipeline_name": "a", "status": "completed", "steps": []})
        await store.save(
            {"execution_id": "r2", "pipeline_name": "b", "status": "completed", "steps": [], "project_id": "p_x"}
        )
        assert [r["execution_id"] for r in await store.list(10, project_id="default")] == ["r1"]
        assert [r["execution_id"] for r in await store.list(10, project_id="p_x")] == ["r2"]
        assert len(await store.list(10)) == 2
        stored = await store.get("r2")
        assert stored is not None and stored["project_id"] == "p_x"
        await store.close()

    asyncio.run(scenario())


def test_jobs_websockets_and_paths_stay_in_their_project(admin_token: str, tmp_path: Path) -> None:
    from starlette.websockets import WebSocketDisconnect

    with TestClient(_app()) as client:
        admin = _h(admin_token)
        _, dana = _user_token(client, admin, "dana", "developer")
        pid = client.post("/api/v1/projects", json={"name": "P"}, headers=_h(dana)).json()["id"]
        default_job, other_job = FakeOrchestrator.jobs
        assert client.get(f"/api/v1/training/jobs/{default_job}", headers=admin).status_code == 200
        assert client.get(f"/api/v1/training/jobs/{other_job}", headers=admin).status_code == 404

        # WebSockets: authenticated, in a project the caller belongs to, and only following that project's runs.
        protocols = [auth.WS_SUBPROTOCOL, dana]
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/api/v1/ws/c1") as socket:
                socket.receive_text()
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/client/c1?project=p_000000000000", subprotocols=protocols) as socket:
                socket.receive_text()
        in_default, in_other = FakeOrchestrator.runs
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(f"/ws/executions/{in_other}", subprotocols=protocols) as socket:
                socket.receive_text()
        with client.websocket_connect(f"/ws/executions/{in_default}", subprotocols=protocols) as socket:
            assert '"connected"' in socket.receive_text()
        with client.websocket_connect(f"/api/v1/ws/c2?project={pid}", subprotocols=protocols) as socket:
            socket.send_text(f"subscribe-execution:{in_default}")
            assert "not found" in socket.receive_text()

        # Paths: another project's uploaded dataset or run output cannot be a stage input.
        files = {"file": ("rows.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")}
        dataset = client.post("/api/v1/datasets/upload", files=files, headers=_h(dana, pid)).json()
        FakeOrchestrator.outputs = {str(tmp_path / "models" / "run-b"): "p_other"}

        def run(path: str, project: str | None = None) -> Any:
            nodes = [{"id": "e", "type": "evaluation", "config": {"model_path": path}}]
            body = {"config": {"pipeline_json": {"nodes": nodes}}}
            return client.post("/api/v1/pipelines/execute", json=body, headers=_h(admin_token, project))

        crossing = run(dataset["path"])
        assert crossing.status_code == 400 and "another project" in crossing.text
        # a refused run is kept in the run history, so Runs lists it with the reason (ISS-0498)
        assert FakeOrchestrator.refused and "another project" in FakeOrchestrator.refused[-1][0]
        crossing = run(str(tmp_path / "models" / "run-b" / "model.safetensors"))
        assert crossing.status_code == 400 and "another project's run" in crossing.text


def test_projects_can_be_renamed_and_deleted_when_empty(admin_token: str) -> None:
    with TestClient(_app()) as client:
        _, dana = _user_token(client, _h(admin_token), "dana", "developer")
        pid = client.post("/api/v1/projects", json={"name": "Old"}, headers=_h(dana)).json()["id"]
        renamed = client.patch(f"/api/v1/projects/{pid}", json={"name": "New"}, headers=_h(dana)).json()
        assert renamed["name"] == "New"
        assert client.patch("/api/v1/projects/default", json={"name": "X"}, headers=_h(admin_token)).status_code == 400
        made = client.post("/api/v1/model-graphs", json={"package": GRAPH}, headers=_h(dana, pid)).json()
        busy = client.delete(f"/api/v1/projects/{pid}", headers=_h(dana))
        assert busy.status_code == 409 and "model graphs" in busy.text
        client.delete(f"/api/v1/model-graphs/{made['id']}", headers=_h(dana, pid))
        assert client.delete(f"/api/v1/projects/{pid}", headers=_h(dana)).status_code == 204
        assert [p["id"] for p in client.get("/api/v1/projects", headers=_h(dana)).json()] == ["default"]


def test_job_lists_follow_the_request_project() -> None:
    from types import SimpleNamespace

    from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator
    from backend.core.tenancy.projects import request_project

    orchestrator = PipelineOrchestrator.__new__(PipelineOrchestrator)
    orchestrator._jobs = {
        i: SimpleNamespace(created_at=i, metadata={"project_id": p} if p else {}, job_type=None, status=None)
        for i, p in enumerate([None, "p_x", "default"])
    }
    assert orchestrator.list_jobs(limit=10)["total"] == 3
    token = request_project.set("p_x")
    try:
        assert orchestrator.list_jobs(limit=10)["total"] == 1
    finally:
        request_project.reset(token)
    assert orchestrator.list_jobs(limit=10, project_id="default")["total"] == 2


def test_inputs_at_any_depth_and_platform_files_are_screened(admin_token: str, tmp_path: Path) -> None:
    """ISS-0416: a checkpoint (``resume_from``), a nested setting or a list entry naming another project's output is
    refused like a ``*_path`` setting, and so is a platform file under the runtime folder."""
    FakeOrchestrator.outputs = {str(tmp_path / "models" / "run-b"): "p_other"}
    other = str(tmp_path / "models" / "run-b" / "checkpoint-10")

    with TestClient(_app()) as client:

        def run(config: dict[str, Any]) -> Any:
            nodes = [{"id": "t", "type": "training", "config": config}]
            return client.post(
                "/api/v1/pipelines/execute", json={"config": {"pipeline_json": {"nodes": nodes}}}, headers=_h(admin_token)
            )

        for config in ({"resume_from": other}, {"dataset_config": {"dataset_path": other}}, {"extra": [other]}):
            crossing = run(config)
            assert crossing.status_code == 400 and "another project's run" in crossing.text, config
        for private in (
            settings.RUNTIME_PATH / "keys" / "secrets.key",
            settings.USER_CONFIG_PATH / "settings.json",
            tmp_path / "runs.db",  # this test's run store
            settings.RUNTIME_PATH,  # holds all of them
        ):
            refused = run({"resume_from": str(private)})
            assert refused.status_code == 400 and "platform file" in refused.text, private

        # A project output folder names its project, so no recorded run is needed (ISS-0416, phase 0b).
        folder = settings.MODEL_STORAGE_PATH / "training" / "p_0000000000bb" / "j9"
        crossing = run({"resume_from": str(folder)})
        assert crossing.status_code == 400 and "another project's output folder" in crossing.text


def test_literal_paths_skip_references_and_hub_names() -> None:
    config = {
        "model_path": "openai-community/gpt2",
        "resume_from": "@stage:train:model",
        "name": "my run",
        "dataset_config": {"dataset_path": "/data/a.jsonl", "split": "train"},
        "files": ["./b.csv", "c.csv"],
    }
    found = pipeline_routes._literal_paths({"nodes": [{"id": "t", "config": config}]})
    assert found == ["openai-community/gpt2", "/data/a.jsonl", "./b.csv"]


def test_people_picked_while_creating_a_project_join_it_as_developers(admin_token: str) -> None:
    """ISS-0607: the ids the New Project dialog sent were ignored."""
    with TestClient(_app()) as client:
        admin = _h(admin_token)
        dana_id, dana = _user_token(client, admin, "dana", "developer")
        vic_id, vic = _user_token(client, admin, "vic", "viewer")
        body = {"name": "Vision", "member_ids": [vic_id, vic_id, dana_id]}
        project = client.post("/api/v1/projects", json=body, headers=_h(dana)).json()
        members = client.get(f"/api/v1/projects/{project['id']}/members", headers=_h(dana)).json()
        assert {m["user_id"]: m["role"] for m in members} == {dana_id: "admin", vic_id: "developer"}
        assert project["id"] in {p["id"] for p in client.get("/api/v1/projects", headers=_h(vic)).json()}

        refused = client.post("/api/v1/projects", json={"name": "Other", "member_ids": ["ghost"]}, headers=_h(dana))
        assert refused.status_code == 400
        assert "Other" not in {p["name"] for p in client.get("/api/v1/projects", headers=admin).json()}
