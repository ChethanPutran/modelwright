"""Sweeps over a recipe (d21 "Sweeps"): the runner against fake runs, and the routes over a real sweep store."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient

from backend.api.routes import sweeps as sweep_routes
from backend.core.features.sweeps import SweepService, SweepStateError, SweepStore
from backend.core.features.sweeps.models import SweepError, SweepNotFoundError
from backend.core.features.training.recipes import RecipeNotFoundError
from backend.dependencies import training as training_deps

LABELS = {"learning_rate": "Learning rate", "batch_size": "Batch size", "num_epochs": "Epochs"}


class FakeRuns:
    """Trials' pipeline runs: started ids, settable snapshots and the control actions received."""

    def __init__(self) -> None:
        self.started: list[dict[str, Any]] = []
        self.snapshots: dict[str, dict[str, Any]] = {}
        self.actions: list[tuple[str, str]] = []

    async def start(self, pipeline_json: dict[str, Any], project_id: str, user_id: str | None) -> str:
        self.started.append(pipeline_json)
        execution_id = f"run-{len(self.started)}"
        self.set(execution_id, "running", [])
        return execution_id

    def set(self, execution_id: str, status: str, values: list[float], metric: str = "val_accuracy") -> None:
        series = [{"step": i * 10, "epoch": float(i), metric: v} for i, v in enumerate(values, start=1)]
        step = {"node_id": "train", "type": "model_training", "status": status, "metric_series": series}
        self.snapshots[execution_id] = {"execution_id": execution_id, "status": status, "steps": [step]}

    async def snapshot(self, execution_id: str) -> dict[str, Any] | None:
        return self.snapshots.get(execution_id)

    async def control(self, execution_id: str, action: str) -> None:
        self.actions.append((execution_id, action))


class FakeRecipes:
    """One recipe per project; a learning rate above 1 is not a valid setting."""

    def __init__(self) -> None:
        self.revision = 1

    def recipe(self, recipe_id: str, project_id: str) -> dict[str, Any]:
        if recipe_id != "rc_a" or project_id != "default":
            raise RecipeNotFoundError(recipe_id)
        settings = {"num_epochs": 3, "learning_rate": 0.001, "batch_size": 8}
        return {"id": "rc_a", "revision": self.revision, "settings": settings, "dataset_id": "ds_1"}

    def recipe_at(self, recipe_id: str, project_id: str, revision: int) -> dict[str, Any]:
        found = self.recipe(recipe_id, project_id)
        if revision > self.revision:
            raise ValueError(f"no revision {revision}")
        return {**found, "revision": revision}  # every revision keeps its own settings

    def validate(self, settings: dict[str, Any]) -> dict[str, Any]:
        if float(settings.get("learning_rate", 0)) > 1:
            raise ValueError("learning_rate must be <= 1")
        return settings

    def pipeline(self, recipe: dict[str, Any], settings: dict[str, Any], name: str) -> dict[str, Any]:
        return {"name": name, "settings": settings}

    def setting_label(self, key: str) -> str | None:
        return LABELS.get(key)


def _body(**changes: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "name": "lr x batch",
        "recipe_id": "rc_a",
        "strategy": "grid",
        "objective": {"metric": "val_accuracy", "direction": "maximize"},
        "max_trials": 10,
        "parallel_trials": 2,
        "search_space": [
            {"key": "batch_size", "label": "", "kind": "choice", "values": [8, 16]},
            {"key": "learning_rate", "label": "", "kind": "choice", "values": [0.001, 0.01]},
        ],
        "pruner": {"kind": "median", "warmup_epochs": 1},
    }
    return {**body, **changes}


def _service(tmp_path: Path) -> tuple[SweepService, FakeRuns, FakeRecipes]:
    runs, recipes = FakeRuns(), FakeRecipes()
    store = SweepStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    return SweepService(store, runs, recipes, poll_seconds=3600), runs, recipes


def test_a_grid_sweep_runs_its_trials_prunes_and_completes(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, runs, _ = _service(tmp_path)
        sweep = await service.create("default", _body(), "u1", "Ada")
        assert sweep["max_trials"] == 4  # the grid has four points
        tick = service.runner(sweep["id"]).tick
        await tick()
        assert len(runs.started) == 2  # parallel_trials
        assert runs.started[0]["settings"]["batch_size"] == 8 and runs.started[0]["name"] == "lr x batch · trial 1"
        # A trial's run records which sweep and trial it was (D22 §5).
        trials = [p["origin"]["sweep"] for p in runs.started]
        assert trials == [{"id": sweep["id"], "trial": 1}, {"id": sweep["id"], "trial": 2}]
        runs.set("run-1", "completed", [0.5, 0.7, 0.8])
        runs.set("run-2", "running", [0.6])
        await tick()
        trials = await service.trials("default", sweep["id"])
        assert trials[0]["status"] == "completed" and trials[0]["objective_value"] == 0.8
        assert trials[0]["epochs_completed"] == 3 and trials[0]["epochs_total"] == 3
        assert len(runs.started) == 3
        # Trial 3 falls behind the median of trials 1 and 2 at epoch 1: pruned and its run stopped.
        runs.set("run-2", "completed", [0.6, 0.65, 0.7])
        runs.set("run-3", "running", [0.1])
        await tick()
        trials = await service.trials("default", sweep["id"])
        assert trials[2]["status"] == "pruned" and ("run-3", "stop") in runs.actions
        runs.set("run-4", "completed", [0.7, 0.8, 0.9])
        await tick()
        assert not await tick()  # the grid is done
        done = await service.get("default", sweep["id"])
        assert done["status"] == "completed" and done["trials_completed"] == 3 and done["trials_pruned"] == 1
        assert done["best"] == {"trial_number": 4, "value": 0.9, "params": {"batch_size": 16, "learning_rate": 0.01}}
        assert done["search_space"][0]["label"] == "Batch size" and done["objective"]["metric_label"] == "accuracy"
        execution_id = await service.train_best("default", sweep["id"], "u1")
        assert runs.started[-1]["settings"]["learning_rate"] == 0.01 and execution_id == "run-5"
        await service.shutdown()

    asyncio.run(scenario())


def test_pause_resume_and_stop_reach_the_trials_runs(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, runs, _ = _service(tmp_path)
        sweep = await service.create("default", _body(strategy="random", max_trials=6), "u1", "Ada")
        await service.runner(sweep["id"]).tick()
        paused = await service.control("default", sweep["id"], "pause")
        assert paused["status"] == "paused" and ("run-1", "pause") in runs.actions
        runs.set("run-1", "completed", [0.5])
        await service.runner(sweep["id"]).tick()
        assert len(runs.started) == 2  # a paused sweep starts no trial
        with pytest.raises(SweepStateError):
            await service.control("default", sweep["id"], "pause")
        assert (await service.control("default", sweep["id"], "resume"))["status"] == "running"
        assert ("run-2", "resume") in runs.actions
        stopped = await service.control("default", sweep["id"], "stop")
        assert stopped["status"] == "stopped" and ("run-2", "stop") in runs.actions
        trials = await service.trials("default", sweep["id"])
        assert [t["status"] for t in trials] == ["completed", "stopped"]
        assert not await service.runner(sweep["id"]).tick()
        await service.shutdown()

    asyncio.run(scenario())


def test_a_recipe_saved_again_does_not_change_the_sweep_and_train_best_refuses(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, runs, recipes = _service(tmp_path)
        sweep = await service.create("default", _body(parallel_trials=1), "u1", "Ada")
        await service.runner(sweep["id"]).tick()
        runs.set("run-1", "completed", [0.5])
        recipes.revision = 2
        await service.runner(sweep["id"]).tick()
        assert (await service.get("default", sweep["id"]))["status"] != "failed"  # trials stay on revision 1
        with pytest.raises(SweepStateError, match="revision"):
            await service.train_best("default", sweep["id"], "u1")
        await service.shutdown()

    asyncio.run(scenario())


def test_failed_trials_fail_the_sweep(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, runs, _ = _service(tmp_path)
        sweep = await service.create("default", _body(strategy="random", parallel_trials=3), "u1", "Ada")
        await service.runner(sweep["id"]).tick()
        for n in (1, 2, 3):
            runs.set(f"run-{n}", "failed", [])
        assert not await service.runner(sweep["id"]).tick()
        assert (await service.get("default", sweep["id"]))["status"] == "failed"
        await service.shutdown()

    asyncio.run(scenario())


def test_sweeps_resume_after_a_restart(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, runs, recipes = _service(tmp_path)
        await service.create("default", _body(), "u1", "Ada")
        await service.shutdown()
        restarted = SweepService(service.store, runs, recipes, poll_seconds=3600)
        assert await restarted.resume_unfinished() == 1
        await restarted.shutdown()

    asyncio.run(scenario())


# ---------------------------------------------------------------- routes


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    service, _, _ = _service(tmp_path)
    app = FastAPI()

    @app.middleware("http")
    async def project_header(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.project_id = request.headers.get("X-Project-Id") or "default"
        return await call_next(request)

    app.include_router(sweep_routes.router, prefix="/api/v1")
    app.dependency_overrides[training_deps.get_sweep_service] = lambda: service
    with TestClient(app) as test_client:
        yield test_client


def test_routes_create_list_read_and_control_a_sweep(client: TestClient) -> None:
    created = client.post("/api/v1/sweeps", json=_body())
    assert created.status_code == 201, created.text
    sweep_id = created.json()["id"]
    assert sweep_id.startswith("sw_") and created.json()["status"] == "running"
    assert [s["id"] for s in client.get("/api/v1/sweeps").json()] == [sweep_id]
    assert client.get(f"/api/v1/sweeps/{sweep_id}").json()["strategy"] == "grid"
    assert isinstance(client.get(f"/api/v1/sweeps/{sweep_id}/trials").json(), list)
    assert client.post(f"/api/v1/sweeps/{sweep_id}/explode").status_code == 400
    assert client.post(f"/api/v1/sweeps/{sweep_id}/train-best").status_code == 409  # nothing completed yet
    assert client.post(f"/api/v1/sweeps/{sweep_id}/stop").json()["status"] == "stopped"
    assert client.post(f"/api/v1/sweeps/{sweep_id}/resume").status_code == 409


def test_routes_keep_sweeps_in_their_project_and_validate(client: TestClient) -> None:
    sweep_id = client.post("/api/v1/sweeps", json=_body()).json()["id"]
    other = {"X-Project-Id": "p_other"}
    assert client.get("/api/v1/sweeps", headers=other).json() == []
    for path in (f"/api/v1/sweeps/{sweep_id}", f"/api/v1/sweeps/{sweep_id}/trials", "/api/v1/sweeps/sw_nope"):
        assert client.get(path, headers=other).status_code == 404, path
    assert client.post(f"/api/v1/sweeps/{sweep_id}/stop", headers=other).status_code == 404
    assert client.post("/api/v1/sweeps", json=_body(), headers=other).status_code == 400  # no such recipe there
    bad_lr = _body(search_space=[{"key": "learning_rate", "label": "", "kind": "choice", "values": [5]}])
    assert "not a valid training setting" in client.post("/api/v1/sweeps", json=bad_lr).json()["detail"]
    unknown = _body(search_space=[{"key": "colour", "label": "", "kind": "choice", "values": [1]}])
    assert client.post("/api/v1/sweeps", json=unknown).status_code == 400
    for key, values in (("validation_split", [0.1, 0.2]), ("data_seed", [1, 2])):  # trials scored on different rows
        data_setting = _body(search_space=[{"key": key, "label": "", "kind": "choice", "values": values}])
        assert "cannot vary" in client.post("/api/v1/sweeps", json=data_setting).json()["detail"]
    ranged = _body(search_space=[{"key": "learning_rate", "label": "", "kind": "uniform", "low": 0.1, "high": 0.2}])
    assert "endless" in client.post("/api/v1/sweeps", json=ranged).json()["detail"]
    assert (
        client.post("/api/v1/sweeps", json=_body(objective={"metric": "f9", "direction": "maximize"})).status_code
        == 400
    )


def test_unknown_sweep_is_not_found_in_the_service(tmp_path: Path) -> None:
    async def scenario() -> None:
        service, _, _ = _service(tmp_path)
        with pytest.raises(SweepNotFoundError):
            await service.get("default", "sw_missing")
        await service.store.close()

    asyncio.run(scenario())


def test_a_sweep_is_deleted_with_its_trials_once_it_has_ended(client: TestClient) -> None:
    sweep_id = client.post("/api/v1/sweeps", json=_body()).json()["id"]
    assert client.delete(f"/api/v1/sweeps/{sweep_id}").status_code == 409  # still running: stop it first
    assert client.post(f"/api/v1/sweeps/{sweep_id}/stop").status_code == 200
    assert client.delete(f"/api/v1/sweeps/{sweep_id}", headers={"X-Project-Id": "p_other"}).status_code == 404
    assert client.delete(f"/api/v1/sweeps/{sweep_id}").status_code == 204
    assert client.get(f"/api/v1/sweeps/{sweep_id}").status_code == 404
    assert client.get("/api/v1/sweeps").json() == []


def test_a_sweep_is_renamed_in_any_state(client: TestClient) -> None:
    sweep_id = client.post("/api/v1/sweeps", json=_body()).json()["id"]
    renamed = client.patch(f"/api/v1/sweeps/{sweep_id}", json={"name": "  second pass "})
    assert renamed.status_code == 200 and renamed.json()["name"] == "second pass"  # while it runs
    assert client.get("/api/v1/sweeps").json()[0]["name"] == "second pass"
    assert client.patch(f"/api/v1/sweeps/{sweep_id}", json={"name": " "}).status_code == 400
    assert client.patch(f"/api/v1/sweeps/{sweep_id}", json={"name": "x" * 300}).status_code == 422
    assert (
        client.patch(f"/api/v1/sweeps/{sweep_id}", json={"name": "y"}, headers={"X-Project-Id": "p_other"}).status_code
        == 404
    )
    assert client.patch("/api/v1/sweeps/sw_nope", json={"name": "y"}).status_code == 404
    assert [f["key"] for f in client.get("/api/v1/sweeps/forms/rename").json()["fields"]] == ["name"]


class FakePipelines:
    """Saved pipelines for sweeps: one pipeline at revision 3 whose training step names the recipe."""

    def __init__(self) -> None:
        self.laid: list[tuple[str, int, dict[str, Any]]] = []

    async def check(self, pipeline_id: str, project_id: str, recipe_id: str) -> int:
        if pipeline_id != "pl_1":
            raise SweepError(f"No saved pipeline {pipeline_id!r}")
        return 3

    async def trial_pipeline(
        self, pipeline_id: str, revision: int, project_id: str, recipe: dict[str, Any], params: dict[str, Any], name: str
    ) -> dict[str, Any]:
        self.laid.append((pipeline_id, revision, params))
        return {"name": name, "nodes": [], "origin": {"pipeline_id": pipeline_id, "pipeline_revision": revision}}


def test_a_sweep_over_a_saved_pipeline_runs_that_pipeline_at_its_revision(tmp_path: Path) -> None:
    async def scenario() -> None:
        runs, recipes, pipelines = FakeRuns(), FakeRecipes(), FakePipelines()
        store = SweepStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
        service = SweepService(store, runs, recipes, poll_seconds=3600, pipelines=pipelines)
        sweep = await service.create("default", _body(pipeline_id="pl_1"), "u1", "Ada")
        assert (sweep["pipeline_id"], sweep["pipeline_revision"]) == ("pl_1", 3)
        await service.runner(sweep["id"]).tick()
        assert [p[:2] for p in pipelines.laid] == [("pl_1", 3), ("pl_1", 3)]
        assert pipelines.laid[0][2] == {"batch_size": 8, "learning_rate": 0.001}
        # Each trial is a run of the saved pipeline and still records which sweep trial it was.
        assert runs.started[0]["origin"] == {
            "pipeline_id": "pl_1", "pipeline_revision": 3, "sweep": {"id": sweep["id"], "trial": 1},
        }
        with pytest.raises(SweepError, match="No saved pipeline"):
            await service.create("default", _body(pipeline_id="pl_gone"), "u1", "Ada")
        await service.shutdown()

    asyncio.run(scenario())


def test_the_new_sweep_form_offers_only_settings_a_sweep_can_vary() -> None:
    from backend.controllers.create_forms import sweep_form
    from backend.core.features.sweeps.space import UNSEARCHABLE_KEYS
    from backend.core.features.training import recipes

    assert UNSEARCHABLE_KEYS <= {f["key"] for f in recipes.training_fields()}  # every excluded key is a real setting
    space_field = next(f for f in sweep_form().fields if f.key == "search_space")
    offered = {o.value for o in next(f for f in space_field.item_fields or [] if f.key == "key").options}
    assert "learning_rate" in offered and not offered & UNSEARCHABLE_KEYS
