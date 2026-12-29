"""d21 Home and build: saved pipelines, sidebar, empty states, project overview, activity, notifications and search,
against real stores (run store, workspace store, identity, datasets, graphs) in a temporary runtime folder."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.routes import auth as auth_routes
from backend.api.routes import datasets as dataset_routes
from backend.api.routes import model_studio as studio_routes
from backend.api.routes import pipeline as pipeline_routes
from backend.api.routes import projects as project_routes
from backend.api.routes import workspace as workspace_routes
from backend.controllers import recipe_controller
from backend.controllers.dataset_controller import DatasetController
from backend.controllers.recipe_controller import RecipeController
from backend.core.engines.datasets.store import DatasetStore
from backend.core.engines.model_studio.store import ModelGraphStore
from backend.core.features.training.recipes import RecipeStore
from backend.core.features.workspace import overview
from backend.core.features.workspace import store as workspace_store
from backend.core.pipeline.engine.metric_series import headline_metric
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.config import settings
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.dependencies import controller as controller_deps

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
DOCUMENT: dict[str, Any] = {
    "nodes": [
        {"id": "prep", "type": "preprocessing", "name": "Preprocess", "settings": {}, "position": {"x": 0, "y": 0}},
        {
            "id": "train",
            "type": "training",
            "name": "Train",
            "summary": "3 epochs",
            "settings": {"num_epochs": 3},
            "position": {"x": 200, "y": 0},
        },
    ],
    "edges": [{"source": "prep", "target": "train"}],
}


class FakeOrchestrator:
    """The orchestrator's read side over a real run store; no live runs."""

    run_store: RunStore
    active_executions: dict[str, Any] = {}

    def list_executions(self, limit: int = 20, project_id: str | None = None) -> list[dict[str, Any]]:
        return []

    async def list_executions_with_history(
        self, limit: int = 20, project_id: str | None = None
    ) -> list[dict[str, Any]]:
        runs = await self.run_store.list(limit, project_id=project_id)
        for run in runs:
            run["headline_metric"] = headline_metric(run.get("steps") or [])
        return runs

    async def execution_project(self, execution_id: Any) -> str | None:
        stored = await self.run_store.get(str(execution_id))
        return str(stored["project_id"]) if stored else None

    async def path_projects(self, path: str) -> set[str]:
        return set()


ORCHESTRATOR = FakeOrchestrator()


def _run(
    number: int,
    status: str,
    *,
    project: str = "default",
    accuracy: float | None = None,
    pipeline_id: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    started = T0 + timedelta(hours=number)
    train: dict[str, Any] = {
        "node_id": "train",
        "name": "Train",
        "type": "model_training",
        "status": "completed" if status == "completed" else "failed" if status == "failed" else "running",
        "progress": 40.0,
        "settings": {"num_epochs": 3},
        "metric_series": [{"step": 1, "epoch": 2, "val_accuracy": accuracy}] if accuracy is not None else [],
        "error": error,
        "depends_on": ["prep"],
    }
    prep = {"node_id": "prep", "name": "Preprocess", "type": "data_processing", "status": "completed", "depends_on": []}
    return {
        "execution_id": f"00000000-0000-0000-0000-{number:012d}",
        "pipeline_name": "retina",
        "pipeline_id": pipeline_id,
        "project_id": project,
        "run_number": number,
        "status": status,
        "started_at": started.isoformat(),
        "ended_at": (started + timedelta(minutes=30)).isoformat() if status in ("completed", "failed") else None,
        "error": error,
        "steps": [prep, train],
    }


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """An app with authentication off (the local default) and every store in ``tmp_path``."""
    asyncio.run(identity.reset_identity_store())
    asyncio.run(workspace_store.reset_workspace_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "API_TOKENS", "")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    monkeypatch.setattr(studio_routes._controller, "store", ModelGraphStore(tmp_path / "graphs"))
    monkeypatch.setattr(dataset_routes, "_controller", DatasetController(DatasetStore(tmp_path / "uploads", 2**20)))
    monkeypatch.setattr(controller_deps, "get_orchestrator", lambda: ORCHESTRATOR)
    monkeypatch.setattr(recipe_controller, "_controller", RecipeController(RecipeStore(tmp_path / "recipes")))
    store = RunStore(settings.RUN_STORE_URL)
    asyncio.run(store.start())
    ORCHESTRATOR.run_store = store
    app = FastAPI()
    app.add_middleware(auth.TokenAuthMiddleware, prefix="/api/v1")
    for router in (
        auth_routes.router,
        project_routes.router,
        workspace_routes.router,
        pipeline_routes.router,
        dataset_routes.router,
        studio_routes.graphs_router,
    ):
        app.include_router(router, prefix="/api/v1")
    with TestClient(app) as test_client:
        yield test_client
    asyncio.run(store.close())
    asyncio.run(identity.reset_identity_store())
    asyncio.run(workspace_store.reset_workspace_store())


def _save_runs(*runs: dict[str, Any]) -> None:
    for run in runs:
        asyncio.run(ORCHESTRATOR.run_store.save(run))


def _upload(client: TestClient, name: str = "rows.csv", project: str | None = None) -> dict[str, Any]:
    headers = {"X-Project-Id": project} if project else {}
    response = client.post("/api/v1/datasets/upload", files={"file": (name, b"a,b\n1,2\n")}, headers=headers)
    assert response.status_code in (200, 201), response.text
    return dict(response.json())


# --- saved pipelines ------------------------------------------------------------------------------------------------


def test_saved_pipeline_round_trip_with_revisions_and_conflicts(client: TestClient) -> None:
    created = client.post("/api/v1/pipelines/definitions", json={"name": "retina", "document": DOCUMENT})
    assert created.status_code == 201, created.text
    saved = created.json()
    assert saved["id"].startswith("pl_") and saved["revision"] == 1 and saved["project_id"] == "default"
    assert saved["document"]["nodes"][1]["type"] == "training"
    assert saved["latest_run"] is None

    listed = client.get("/api/v1/pipelines/definitions").json()
    assert [(d["id"], d["nodes"], d["last_run"]) for d in listed] == [(saved["id"], 2, None)]

    path = f"/api/v1/pipelines/definitions/{saved['id']}"
    document = {**DOCUMENT, "nodes": DOCUMENT["nodes"][:1], "edges": []}
    updated = client.put(path, json={"name": "retina v2", "document": document, "base_revision": 1})
    assert updated.status_code == 200, updated.text
    assert (updated.json()["revision"], updated.json()["name"]) == (2, "retina v2")
    stale = client.put(path, json={"name": "x", "document": document, "base_revision": 1})
    assert stale.status_code == 409
    assert client.put(path, json={"name": "x", "document": document}).status_code == 400

    code = client.get(f"{path}/code").json()
    assert code["format"] == "yaml" and "name: retina v2" in code["text"] and "type: preprocessing" in code["text"]
    python = client.get(f"{path}/code", params={"format": "python"}).json()
    assert python["format"] == "python" and "from modelwright import Client, Pipeline" in python["text"]
    assert "pipeline.add_step(" in python["text"] and "client.pipelines.run(pipeline)" in python["text"]
    assert client.get(f"{path}/code", params={"format": "rust"}).status_code == 422

    assert client.delete(path).status_code == 204
    assert client.get(path).status_code == 404
    assert client.delete(path).status_code == 404


def test_saving_moves_a_training_steps_hyperparameters_into_a_recipe(client: TestClient) -> None:
    nodes = [DOCUMENT["nodes"][0], {**DOCUMENT["nodes"][1], "settings": {"num_epochs": 7}}]
    document = {**DOCUMENT, "nodes": nodes}
    saved = client.post("/api/v1/pipelines/definitions", json={"name": "retina", "document": document}).json()
    train = saved["document"]["nodes"][1]["settings"]
    assert "num_epochs" not in train and train["recipe_revision"] == "latest"
    recipe = recipe_controller.get_recipe_controller().store.get(train["recipe"], "default")
    assert recipe["name"] == "retina · Train" and recipe["settings"] == {"num_epochs": 7}
    path = f"/api/v1/pipelines/definitions/{saved['id']}"
    again = client.put(path, json={"name": "retina", "document": saved["document"], "base_revision": 1}).json()
    assert again["document"]["nodes"][1]["settings"] == train  # nothing left to move: no second recipe
    assert len(recipe_controller.get_recipe_controller().store.list("default")) == 1


def test_the_pipeline_page_lists_revisions_and_its_nodes(client: TestClient) -> None:
    saved = client.post("/api/v1/pipelines/definitions", json={"name": "retina", "document": DOCUMENT}).json()
    path = f"/api/v1/pipelines/definitions/{saved['id']}"
    document = {**DOCUMENT, "nodes": DOCUMENT["nodes"][:1], "edges": []}
    client.put(path, json={"name": "retina v2", "document": document, "base_revision": 1})
    page = client.get(f"{path}/overview")
    assert page.status_code == 200, page.text
    body = page.json()
    assert (body["id"], body["revision"], [n["id"] for n in body["nodes"]]) == (saved["id"], 2, ["prep"])
    assert [r["revision"] for r in body["revisions"]] == [2, 1]
    assert all(datetime.fromisoformat(r["saved_at"]).tzinfo for r in body["revisions"])  # ISS-0672
    assert body["recipes"] == [] and body["automations"] == [] and body["artifacts"] == []
    assert client.get("/api/v1/pipelines/definitions/pl_missing/overview").status_code == 404


def test_saved_pipeline_rejects_unknown_stages_bad_edges_and_blank_names(client: TestClient) -> None:
    url = "/api/v1/pipelines/definitions"
    bad_type = {"nodes": [{**DOCUMENT["nodes"][0], "type": "teleport"}], "edges": []}
    assert "teleport" in client.post(url, json={"name": "a", "document": bad_type}).json()["detail"]
    bad_edge = {**DOCUMENT, "edges": [{"source": "prep", "target": "nowhere"}]}
    assert client.post(url, json={"name": "a", "document": bad_edge}).status_code == 400
    twice = {"nodes": [DOCUMENT["nodes"][0], DOCUMENT["nodes"][0]], "edges": []}
    assert client.post(url, json={"name": "a", "document": twice}).status_code == 400
    assert client.post(url, json={"name": "  ", "document": DOCUMENT}).status_code == 400


def test_saved_pipeline_shows_its_latest_run_on_the_canvas(client: TestClient) -> None:
    saved = client.post("/api/v1/pipelines/definitions", json={"name": "retina", "document": DOCUMENT}).json()
    _save_runs(
        _run(1, "completed", accuracy=0.8, pipeline_id=saved["id"]),
        _run(2, "running", accuracy=0.85, pipeline_id=saved["id"]),
        _run(3, "completed", accuracy=0.9),  # not started from the saved pipeline
    )
    asyncio.run(ORCHESTRATOR.run_store.append_log(_run(2, "running")["execution_id"], "epoch 2", node_id="train"))

    definition = client.get(f"/api/v1/pipelines/definitions/{saved['id']}").json()
    run = definition["latest_run"]
    assert definition["latest_execution_id"] == run["execution_id"] == _run(2, "running")["execution_id"]
    assert (run["status"], run["step"], run["steps"]) == ("running", 2, 2)
    assert run["nodes"]["prep"] == {
        "status": "completed",
        "label": None,
        "progress": None,
        "epoch": None,
        "epochs": None,
        "resources": None,
    }
    assert (run["nodes"]["train"]["progress"], run["nodes"]["train"]["epoch"], run["nodes"]["train"]["epochs"]) == (
        0.4,
        2,
        3,
    )
    assert run["log_tail"] and run["log_tail"][-1].endswith("epoch 2")

    summary = client.get("/api/v1/pipelines/definitions").json()[0]
    assert summary["last_run"] == {
        "execution_id": run["execution_id"],
        "run_number": 2,
        "status": "running",
        "current_step": "Train",
        "progress": 0.4,
        "failed_step": None,
    }


def test_saved_pipelines_are_kept_per_project(client: TestClient) -> None:
    project = client.post("/api/v1/projects", json={"name": "Vision"})
    assert project.status_code == 201, project.text
    other = {"X-Project-Id": project.json()["id"]}
    saved = client.post("/api/v1/pipelines/definitions", json={"name": "a", "document": DOCUMENT}, headers=other)
    path = f"/api/v1/pipelines/definitions/{saved.json()['id']}"
    assert client.get(path, headers=other).status_code == 200
    assert client.get(path).status_code == 404
    assert client.get("/api/v1/pipelines/definitions").json() == []
    assert client.delete(path).status_code == 404
    # A project with saved pipelines is not empty.
    assert client.delete(f"/api/v1/projects/{project.json()['id']}").status_code == 409


# --- sidebar and empty states ---------------------------------------------------------------------------------------


def test_sidebar_counts_what_the_project_has_and_says_where_steps_run(client: TestClient) -> None:
    _upload(client)
    client.post("/api/v1/pipelines/definitions", json={"name": "a", "document": DOCUMENT})
    _save_runs(_run(1, "completed"), _run(2, "failed", project="p_000000000000"))
    summary = client.get("/api/v1/workspace/sidebar").json()
    assert summary["counts"] == {"datasets": 1, "builder": 1, "studio": 0, "runs": 1, "artifacts": 0}
    assert summary["executor"] == {"label": f"Local · {settings.PIPELINE_WORKERS} workers idle", "tone": "success"}
    assert summary["status"]["label"].startswith("This machine")


def test_empty_states_name_the_project_and_call_it_new_until_it_has_run(client: TestClient) -> None:
    states = client.get("/api/v1/workspace/empty-states").json()
    assert (states["project_name"], states["project_label"]) == ("Default", "new project")
    assert [a["area"] for a in states["areas"]] == ["runs", "datasets", "models", "deployments"]
    _save_runs(_run(1, "completed"))
    assert client.get("/api/v1/workspace/empty-states").json()["project_label"] is None


# --- overview and activity ------------------------------------------------------------------------------------------


def test_overview_reports_runs_best_metric_and_recent_runs(client: TestClient) -> None:
    _upload(client)
    _save_runs(
        _run(1, "completed", accuracy=0.7),
        _run(2, "completed", accuracy=0.8),
        _run(3, "failed", error="out of memory"),
        _run(4, "completed", accuracy=0.75),
        _run(5, "running", accuracy=0.6),
    )
    data = client.get("/api/v1/projects/default/overview").json()
    assert data["runs"] == {"total": 5, "completed": 3, "running": 1, "failed": 1}
    assert [p["run_number"] for p in data["metric_series"]] == [1, 2, 4, 5]
    best = data["best_metric"]
    assert (best["value"], best["run_number"], best["delta_vs_run_number"]) == (0.8, 2, 1)
    assert best["delta"] == pytest.approx(0.1)
    assert (data["metric_label"], data["metric_short_label"]) == ("Validation accuracy", "Acc")
    assert [r["run_number"] for r in data["recent_runs"]] == [5, 4, 3, 2, 1]
    assert data["recent_runs"][2] == {
        "run_number": 3,
        "execution_id": _run(3, "failed")["execution_id"],
        "pipeline_name": "retina",
        "status": "failed",
        "metric_value": None,
        "duration_seconds": 1800.0,
    }
    assert data["storage_bytes"] == len(b"a,b\n1,2\n")
    # Not recorded by the platform: null, not made up.
    assert data["gpu_hours_month"] is None
    # The registry is read (ISS-0223): no models yet, so zero counts and no production card.
    assert (data["models"], data["production_model"]) == ({"registered": 0, "in_production": 0}, None)


def test_the_best_metric_keeps_the_spelling_of_its_name() -> None:
    best = overview.best_metric([{"run_number": 1, "execution_id": "x", "value": 0.4}], "val_r2")
    assert best is not None and best["label"] == "Best validation R²"  # ISS-0671


def test_project_detail_and_overview_need_access_to_the_project(client: TestClient) -> None:
    detail = client.get("/api/v1/projects/default").json()
    assert (detail["id"], detail["name"], detail["role"]) == ("default", "Default", "admin")
    assert client.get("/api/v1/projects/p_000000000000").status_code == 404
    assert client.get("/api/v1/projects/p_000000000000/overview").status_code == 404
    project = client.post("/api/v1/projects", json={"name": "Vision"})
    assert project.status_code == 201
    assert client.get(f"/api/v1/projects/{project.json()['id']}").json()["member_count"] == 1


def test_activity_lists_runs_and_uploads_newest_first_in_pages(client: TestClient) -> None:
    _save_runs(_run(1, "completed"), _run(2, "failed"), _run(3, "completed", project="p_000000000000"))
    first = client.get("/api/v1/activity", params={"limit": 3}).json()
    # The default project row is made when the store is created, after these runs.
    assert [e["verb"] for e in first["items"]] == ["project_created", "run_failed", "run_started"]
    assert first["items"][1]["text"] == "#2 retina failed"
    rest = client.get("/api/v1/activity", params={"limit": 3, "cursor": first["next_cursor"]}).json()
    assert [e["verb"] for e in rest["items"]] == ["run_finished", "run_started"]
    assert rest["next_cursor"] is None


# --- notifications --------------------------------------------------------------------------------------------------


def test_notifications_follow_finished_and_failed_runs_with_read_state(client: TestClient) -> None:
    _save_runs(_run(1, "completed", accuracy=0.9), _run(2, "failed", error="out of memory"), _run(3, "running"))
    items = client.get("/api/v1/notifications").json()["items"]
    assert [(n["kind"], n["title"], n["read"]) for n in items] == [
        ("run_failed", "Run #2 failed", False),
        ("run_finished", "Run #1 finished", False),
    ]
    assert items[0]["text"] == "Train: out of memory"
    assert client.get("/api/v1/notifications/counts").json() == {"unread": 2, "mentions_unread": 0, "alerts_unread": 1}
    alerts = client.get("/api/v1/notifications", params={"filter": "alerts"}).json()["items"]
    assert [n["kind"] for n in alerts] == ["run_failed"]

    marked = client.patch(f"/api/v1/notifications/{items[0]['id']}", json={"read": True})
    assert marked.status_code == 200 and marked.json()["read"] is True
    assert client.get("/api/v1/notifications/counts").json()["unread"] == 1
    assert (
        client.get("/api/v1/notifications", params={"unread_only": True}).json()["items"][0]["kind"] == "run_finished"
    )
    assert client.patch("/api/v1/notifications/n_unknown", json={"read": True}).status_code == 404

    assert client.post("/api/v1/notifications/read-all").json() == {
        "unread": 0,
        "mentions_unread": 0,
        "alerts_unread": 0,
    }
    other = {"X-Project-Id": "default"}
    assert client.get("/api/v1/notifications/counts", headers=other).json()["unread"] == 0


# --- search ---------------------------------------------------------------------------------------------------------


def test_search_groups_runs_pipelines_datasets_and_actions_of_the_project(client: TestClient) -> None:
    _upload(client, "retina-labels.csv")
    saved = client.post("/api/v1/pipelines/definitions", json={"name": "retina", "document": DOCUMENT}).json()
    _save_runs(_run(1, "completed"), _run(2, "completed", project="p_000000000000"))
    groups = {g["kind"]: g for g in client.get("/api/v1/search", params={"q": "retina"}).json()}
    assert set(groups) == {"actions", "runs", "datasets"}
    assert groups["actions"]["items"][0]["action"] == {"action": "run_pipeline", "params": {"pipeline_id": saved["id"]}}
    assert [i["kind"] for i in groups["runs"]["items"]] == ["run", "pipeline"]
    assert groups["runs"]["items"][0]["label"] == "#1 retina"
    by_number = client.get("/api/v1/search", params={"q": "1", "scope": "runs"}).json()
    assert [g["kind"] for g in by_number] == ["runs"]
    assert client.get("/api/v1/search", params={"q": "zzz"}).json() == []


def test_new_project_candidates_are_empty_without_authentication(client: TestClient) -> None:
    assert client.get("/api/v1/projects/candidates").json() == []


def test_with_authentication_viewers_read_and_outsiders_are_kept_out(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    value = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", auth.hash_token(value))
    admin = {"Authorization": f"Bearer {value}"}
    users = {}
    for name, role in (("vic", "viewer"), ("dana", "developer")):
        user = client.post(
            "/api/v1/auth/users", json={"name": name, "role": role, "email": f"{name}@example.com"}, headers=admin
        ).json()
        token = client.post("/api/v1/auth/tokens", json={"name": "t", "user_id": user["id"]}, headers=admin).json()
        users[name] = {"Authorization": f"Bearer {token['token']}"}

    # The member picker of a new project lists the other enabled users; viewers cannot create projects.
    assert [c["name"] for c in client.get("/api/v1/projects/candidates", headers=users["dana"]).json()] == ["vic"]
    assert client.get("/api/v1/projects/candidates", params={"q": "v"}, headers=admin).json()[0]["name"] == "vic"
    assert client.get("/api/v1/projects/candidates", headers=users["vic"]).status_code == 403

    _save_runs(_run(1, "failed", error="boom"))
    item = client.get("/api/v1/notifications", headers=users["vic"]).json()["items"][0]
    # Marking one's own notification read is a read action; it does not change what others see.
    assert (
        client.patch(f"/api/v1/notifications/{item['id']}", json={"read": True}, headers=users["vic"]).status_code
        == 200
    )
    assert client.get("/api/v1/notifications/counts", headers=users["vic"]).json()["unread"] == 0
    assert client.get("/api/v1/notifications/counts", headers=users["dana"]).json()["unread"] == 1
    # Viewers may not save pipelines.
    denied = client.post(
        "/api/v1/pipelines/definitions", json={"name": "a", "document": DOCUMENT}, headers=users["vic"]
    )
    assert denied.status_code == 403

    # A project the caller is not a member of is not theirs to search or summarise.
    project = client.post("/api/v1/projects", json={"name": "Private"}, headers=users["dana"]).json()
    outsider = {**users["vic"], "X-Project-Id": project["id"]}
    assert client.get("/api/v1/search", params={"q": "a"}, headers=outsider).status_code == 403
    assert client.get("/api/v1/workspace/sidebar", headers=outsider).status_code == 403
    assert client.get(f"/api/v1/projects/{project['id']}/overview", headers=users["vic"]).status_code == 404


def test_onboarding_checklist_ticks_what_the_project_has(client: TestClient) -> None:
    first = client.get("/api/v1/onboarding").json()
    assert (first["done"], first["total"], first["tour_url"]) == (0, 3, None)
    assert [s["id"] for s in first["steps"]] == ["create_project", "add_data", "run_pipeline"]
    _upload(client)
    _save_runs(_run(1, "completed"))
    client.post("/api/v1/projects", json={"name": "Vision"})
    assert [s["done"] for s in client.get("/api/v1/onboarding").json()["steps"]] == [True, True, True]


def test_task_wizard_lists_the_tasks_a_template_exists_for(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.engines.model_studio import templates, wizard

    # Only the built-in templates: an earlier test of this process may have started the app with plugins.
    monkeypatch.setattr(wizard, "TEMPLATES", templates._gallery())
    app = FastAPI()
    app.include_router(studio_routes.studio_router, prefix="/api/v1")
    modalities = TestClient(app).get("/api/v1/model-studio/tasks").json()
    by_id = {m["modality"]: [t["id"] for t in m["tasks"]] for m in modalities}
    assert by_id == {
        "vision": ["classification"],
        "text": ["classification", "language_modeling", "masked_language_modeling", "seq2seq"],
        "tabular": ["regression", "classification"],
        "time_series": ["classification"],
    }


def test_activity_shows_a_promoted_checkpoint_with_who_promoted_it(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.features.registry.store import RegistryStore
    from backend.dependencies import ship

    registry = RegistryStore(f"sqlite+aiosqlite:///{tmp_path / 'registry.db'}")
    monkeypatch.setattr(ship, "get_registry", lambda: registry)
    run_id = "6c1e5c1e-0000-0000-0000-000000000001"
    promoted = str(tmp_path / "models" / "promoted" / run_id / "train" / "ck_20")

    async def register() -> None:
        await registry.create_model("default", "retina", "text_generation", None, "ada")
        await registry.add_version(
            "default", "retina", str(tmp_path / "models" / "out"), execution_id=run_id, created_by="ada"
        )
        await registry.add_version(
            "default", "retina", promoted, execution_id=run_id, node_id="train", created_by="ada"
        )

    client.portal.call(register)
    items = client.get("/api/v1/activity").json()["items"]
    events = [e for e in items if e["verb"] == "model_promoted"]
    assert len(events) == 1  # the version from a run's model folder is not a promotion
    event = events[0]
    assert event["text"] == "Checkpoint ck_20 of run 6c1e5c1e promoted to retina v2"
    assert event["target"] == {"kind": "model_version", "id": "retina:2", "label": "retina v2"}
    assert event["actor"]["name"] == "ada"
    client.portal.call(registry.close)
