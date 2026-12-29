"""Experiments (ISS-0581): planning, the runner against fake runs, the routes, and a real run of two graphs."""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient

from backend.api.routes import experiments as routes
from backend.api.schemas.experiments import Experiment, ExperimentCreate, ExperimentEstimate
from backend.controllers.experiment_adapters import PlatformExperimentSource
from backend.core.engines.datasets.store import DatasetStore
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.store import ModelGraphStore
from backend.core.engines.model_studio.templates import get_template
from backend.core.features.experiments import ExperimentError, ExperimentService, ExperimentStateError, ExperimentStore
from backend.core.features.experiments.plan import plan, run_pipeline
from backend.core.platform.config import settings
from backend.dependencies import training as training_deps


class FakeRuns:
    """The runs of an experiment: started pipelines, settable snapshots and the control actions received."""

    def __init__(self) -> None:
        self.started: list[dict[str, Any]] = []
        self.snapshots: dict[str, dict[str, Any]] = {}
        self.actions: list[tuple[str, str]] = []

    async def start(self, pipeline_json: dict[str, Any], project_id: str, user_id: str | None) -> str:
        self.started.append(pipeline_json)
        execution_id = f"run-{len(self.started)}"
        self.set(execution_id, "running")
        return execution_id

    def set(self, execution_id: str, status: str, error: str | None = None, **metrics: float) -> None:
        step = {"type": "model_training", "status": status, "metrics": metrics, "train_seconds": 10.0, "error": error}
        self.snapshots[execution_id] = {"execution_id": execution_id, "status": status, "steps": [step]}

    async def snapshot(self, execution_id: str) -> dict[str, Any] | None:
        return self.snapshots.get(execution_id)

    async def control(self, execution_id: str, action: str) -> None:
        self.actions.append((execution_id, action))


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "INPUT_PATH_ROOTS", [str(tmp_path)])
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(80, 16)), columns=[f"f{i}" for i in range(16)])
    frame["price"] = frame["f0"] * 3 + 1
    path = tmp_path / "rows.csv"
    frame.to_csv(path, index=False)
    return path


@pytest.fixture
def source(tmp_path: Path) -> PlatformExperimentSource:
    return PlatformExperimentSource(DatasetStore(tmp_path / "uploads", 2**24), ModelGraphStore(tmp_path / "graphs"))


def _graph(source: PlatformExperimentSource, change: Callable[[dict[str, Any]], None] | None = None) -> str:
    template = get_template("mlp_regressor")
    assert template is not None
    package = copy.deepcopy(template["package"])
    if change:
        change(package)
    return str(source.graphs.create(ModelPackage.model_validate(package), "default")["id"])


def _body(source: PlatformExperimentSource, data: Path, **changes: Any) -> dict[str, Any]:
    body = {
        "name": "Two copies",
        "dataset": str(data),
        "seeds": [1, 2],
        "base_settings": {"num_epochs": 2, "batch_size": 16, "validation_split": 0.2},
        "metric": "val_r2",
        "arms": [
            {"label": "Paper", "model_graph": _graph(source)},
            {"label": "Faster", "model_graph": _graph(source), "settings": {"learning_rate": 0.01}},
        ],
    }
    return ExperimentCreate.model_validate({**body, **changes}).model_dump()


def _service(tmp_path: Path, source: PlatformExperimentSource) -> tuple[ExperimentService, FakeRuns]:
    runs = FakeRuns()
    store = ExperimentStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    return ExperimentService(store, runs, source, poll_seconds=3600), runs


# ---------------------------------------------------------------- planning


def test_the_plan_pins_every_arm_and_counts_what_it_costs(source: PlatformExperimentSource, data: Path) -> None:
    definition, _ = plan(_body(source, data), "default", source)
    paper, faster = definition["arms"]
    assert (definition["metric"], definition["direction"], definition["baseline"]) == ("r2", "maximize", "Paper")
    assert definition["base_settings"]["max_steps"] == 0  # the epochs decide, not the stage's cap of 200 steps
    assert paper["graph_revision"].startswith("sha256:") and paper["steps"] == 2 * 4  # 64 rows in batches of 16
    # Linear layers cost 2 x in x out per sample, three times that with the backward pass.
    package = source.graphs.get(paper["model_graph"])["package"]
    nodes = next(iter(package["definitions"].values()))["nodes"]
    linear = [n["params"] for n in nodes if n["op"].startswith("core.nn.Linear")]
    per_sample = sum(2 * p["in_features"] * p["out_features"] for p in linear)
    assert paper["training_flops"] == 3 * per_sample * 2 * 64
    assert faster["parameters"] == paper["parameters"] > 0
    experiment = {**definition, "id": "exp_1"}
    config = run_pipeline(experiment, {"arm": "Faster", "seed": 2})["nodes"][0]["config"]
    assert (config["seed"], config["data_seed"], config["learning_rate"], config["num_epochs"]) == (2, 0, 0.01, 2)
    assert config["graph_revision"] == faster["graph_revision"]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"metric": "acuracy"}, "No task reports the metric 'acuracy'"),
        ({"base_settings": {"seed": 3}}, "sets seed, which the experiment decides itself"),
        ({"base_settings": {"colour": 1}}, "Unknown training setting"),
        ({"dataset": "nope"}, "Unknown dataset 'nope'"),
        ({"dataset": "/etc/passwd"}, "outside the folders"),
        ({"arms": [{"label": "A", "model_graph": "mg_000000000000"}]}, "Unknown model graph"),
    ],
)
def test_a_request_that_cannot_run_is_refused_with_the_reason(
    source: PlatformExperimentSource, data: Path, changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(ExperimentError, match=message):
        plan(_body(source, data, **changes), "default", source)


def test_an_arm_may_not_change_what_it_is_evaluated_on(source: PlatformExperimentSource, data: Path) -> None:
    body = _body(source, data)
    body["arms"][1]["settings"] = {"validation_split": 0.5}
    with pytest.raises(ExperimentError, match="evaluated differently"):
        plan(body, "default", source)


def test_graphs_and_datasets_of_another_project_are_unknown(source: PlatformExperimentSource, data: Path) -> None:
    with pytest.raises(ExperimentError, match="Unknown model graph"):
        plan(_body(source, data), "p_other", source)


# ---------------------------------------------------------------- the runner


def test_an_experiment_runs_every_seed_of_every_arm_and_compares_them(
    tmp_path: Path, source: PlatformExperimentSource, data: Path
) -> None:
    async def scenario() -> None:
        service, runs = _service(tmp_path, source)
        accepted = await service.create("default", _body(source, data, parallel_runs=2), "u1")
        assert [(r["arm"], r["seed"], r["status"]) for r in accepted["runs"]] == [
            ("Paper", 1, "queued"), ("Paper", 2, "queued"), ("Faster", 1, "queued"), ("Faster", 2, "queued"),
        ]  # fmt: skip
        tick = service.runner(accepted["id"]).tick
        await tick()
        # Seed by seed, so the first two runs can already be compared.
        assert [p["name"] for p in runs.started] == ["Two copies · Paper · seed 1", "Two copies · Faster · seed 1"]
        runs.set("run-1", "completed", val_r2=0.5, train_loss=1.0)
        runs.set("run-2", "completed", val_r2=0.7, train_loss=float("nan"))
        await tick()
        early = await service.get("default", accepted["id"])
        assert early["comparisons"][0]["mean_difference"] == 0.2 and early["comparisons"][0]["significant"] is None
        assert early["eta_seconds"] is not None
        runs.set("run-3", "completed", val_r2=0.6)
        runs.set("run-4", "failed", error="out of memory")
        assert not await tick()
        done = Experiment.model_validate(await service.get("default", accepted["id"]))
        assert done.status == "completed" and done.ended_at is not None and done.eta_seconds is None
        paper, faster = done.arms
        assert (paper.metrics["r2"].n, paper.metrics["r2"].mean) == (2, pytest.approx(0.55))
        assert paper.wall_seconds == 10.0 and faster.metrics["r2"].n == 1 and "train_loss" not in faster.metrics
        failed = done.runs[-1]
        assert (failed.arm, failed.seed, failed.status, failed.error) == ("Faster", 2, "failed", "out of memory")
        page, more = await service.page("default", 10, 0)
        assert page[0]["runs_completed"] == 3 and page[0]["runs_total"] == 4 and not more
        await service.shutdown()

    asyncio.run(scenario())


def test_pause_resume_and_stop_act_on_the_whole_experiment(
    tmp_path: Path, source: PlatformExperimentSource, data: Path
) -> None:
    async def scenario() -> None:
        service, runs = _service(tmp_path, source)
        experiment_id = (await service.create("default", _body(source, data), "u1"))["id"]
        tick = service.runner(experiment_id).tick
        await tick()
        paused = await service.control("default", experiment_id, "pause")
        assert paused["status"] == "paused" and paused["runs"][0]["status"] == "paused"
        runs.set("run-1", "completed", val_r2=0.5)
        await tick()
        assert len(runs.started) == 1  # a paused experiment starts nothing
        await service.control("default", experiment_id, "resume")
        await tick()
        stopped = await service.control("default", experiment_id, "stop")
        assert runs.actions == [("run-1", "pause"), ("run-2", "stop")]
        assert [r["status"] for r in stopped["runs"]] == ["completed", "stopped", "stopped", "stopped"]
        assert stopped["arms"][0]["metrics"]["r2"]["mean"] == 0.5  # the finished run is kept
        with pytest.raises(ExperimentStateError):
            await service.control("default", experiment_id, "resume")
        assert not await tick()
        await service.shutdown()

    asyncio.run(scenario())


def test_an_experiment_whose_first_runs_all_fail_ends(
    tmp_path: Path, source: PlatformExperimentSource, data: Path
) -> None:
    async def scenario() -> None:
        service, runs = _service(tmp_path, source)
        body = _body(source, data, parallel_runs=3)
        experiment_id = (await service.create("default", body, "u1"))["id"]
        await service.runner(experiment_id).tick()
        for n in (1, 2, 3):
            runs.set(f"run-{n}", "failed", error="bad data")
        assert not await service.runner(experiment_id).tick()
        ended = await service.get("default", experiment_id)
        assert ended["status"] == "failed" and [r["status"] for r in ended["runs"]].count("stopped") == 1
        await service.shutdown()

    asyncio.run(scenario())


def test_experiments_resume_after_a_restart(tmp_path: Path, source: PlatformExperimentSource, data: Path) -> None:
    async def scenario() -> None:
        service, runs = _service(tmp_path, source)
        await service.create("default", _body(source, data), "u1")
        await service.shutdown()
        restarted = ExperimentService(service.store, runs, source, poll_seconds=3600)
        assert await restarted.resume_unfinished() == 1
        await restarted.shutdown()

    asyncio.run(scenario())


def test_the_estimate_times_the_arms_and_starts_nothing(
    tmp_path: Path, source: PlatformExperimentSource, data: Path
) -> None:
    async def scenario() -> None:
        service, runs = _service(tmp_path, source)
        found = ExperimentEstimate.model_validate(await service.estimate("default", _body(source, data)))
        assert found.runs == 4 and found.seconds is not None and not runs.started
        assert all(arm.steps == 8 and arm.seconds_per_run is not None for arm in found.arms)
        assert (await service.page("default", 10, 0))[0] == []

    asyncio.run(scenario())


# ---------------------------------------------------------------- routes


@pytest.fixture
def client(tmp_path: Path, source: PlatformExperimentSource) -> Iterator[TestClient]:
    service, _ = _service(tmp_path, source)
    app = FastAPI()

    @app.middleware("http")
    async def project_header(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.project_id = request.headers.get("X-Project-Id") or "default"
        return await call_next(request)

    app.include_router(routes.router, prefix="/api/v1")
    app.dependency_overrides[training_deps.get_experiment_service] = lambda: service
    with TestClient(app) as test_client:
        yield test_client


def test_routes_create_page_read_and_control(client: TestClient, source: PlatformExperimentSource, data: Path) -> None:
    body = _body(source, data)
    ids = [client.post("/api/v1/experiments", json=body).json()["id"] for _ in range(3)]
    first = client.get("/api/v1/experiments", params={"limit": 2}).json()
    rest = client.get("/api/v1/experiments", params={"limit": 2, "cursor": first["next_cursor"]}).json()
    assert [e["id"] for e in first["items"] + rest["items"]] == ids[::-1] and rest["next_cursor"] is None
    url = f"/api/v1/experiments/{ids[0]}"
    assert client.get(url).json()["seeds"] == [1, 2]
    assert client.post(f"{url}/explode").status_code == 400
    assert client.post(f"{url}/resume").status_code == 409
    assert client.post(f"{url}/stop").json()["status"] == "stopped"
    assert client.post("/api/v1/experiments/estimate", json=body).json()["runs"] == 4
    assert client.post("/api/v1/experiments", json={**body, "metric": "nope"}).status_code == 400


def test_experiments_stay_in_their_project(client: TestClient, source: PlatformExperimentSource, data: Path) -> None:
    experiment_id = client.post("/api/v1/experiments", json=_body(source, data)).json()["id"]
    other = {"X-Project-Id": "p_other"}
    assert client.get("/api/v1/experiments", headers=other).json()["items"] == []
    assert client.get(f"/api/v1/experiments/{experiment_id}", headers=other).status_code == 404
    assert client.post(f"/api/v1/experiments/{experiment_id}/stop", headers=other).status_code == 404
