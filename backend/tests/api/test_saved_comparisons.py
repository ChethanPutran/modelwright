"""Saved run comparisons, the kind a run is compared as, and the metrics each stage declares for Compare."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.api.routes import comparisons as routes
from backend.core.features.comparisons.store import ComparisonError, ComparisonNotFoundError, ComparisonStore
from backend.core.features.experiments import ExperimentNotFoundError, get_experiment_store
from backend.core.pipeline.engine.compare_metrics import compare_for, primary_kind
from backend.core.pipeline.engine.stage_catalog import stage_catalog
from backend.dependencies.controller import get_pipeline_controller
from backend.main import app

ACTOR = {"id": "u1", "name": "Asha", "kind": "user"}
RUNS = {
    "t1": {"project_id": "default", "steps": [{"type": "model_training"}]},
    "t2": {"project_id": "default", "steps": [{"type": "preprocessing"}, {"type": "model_training"}]},
    "e1": {"project_id": "default", "steps": [{"type": "model_evaluation"}]},
    "d1": {"project_id": "default", "steps": [{"type": "preprocessing"}]},
    "other": {"project_id": "someone-else", "steps": [{"type": "model_training"}]},
}


class _Orchestrator:
    async def execution_snapshot(self, run_id: str) -> dict[str, Any] | None:
        return RUNS.get(run_id)


class _Controller:
    orchestrator = _Orchestrator()


class _Experiments:
    async def get(self, experiment_id: str, project_id: str) -> dict[str, Any]:
        if (experiment_id, project_id) != ("exp_1", "default"):
            raise ExperimentNotFoundError(experiment_id)
        return {"id": experiment_id}


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    app.dependency_overrides[routes.get_comparison_store] = lambda: ComparisonStore(tmp_path)
    app.dependency_overrides[get_pipeline_controller] = lambda: _Controller()
    app.dependency_overrides[get_experiment_store] = lambda: _Experiments()
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_a_run_is_compared_as_the_kind_that_matters_most() -> None:
    assert primary_kind(["data", "train", "evaluate"]) == "train"
    assert primary_kind(["data", "evaluate"]) == "evaluate"
    assert primary_kind(["data"]) == "data"
    assert primary_kind([]) == "other"


def test_stages_declare_what_compare_lines_up() -> None:
    by_id = {s["id"]: s["compare"] for s in stage_catalog()}
    assert by_id["training"]["kind"] == "train" and by_id["evaluation"]["kind"] == "evaluate"
    train = {m["key"]: m for m in by_id["training"]["metrics"]}
    assert train["val_accuracy"]["better"] == "max" and train["val_loss"]["better"] == "min"
    assert {m["source"] for m in by_id["training"]["metrics"]} == {"series"}
    assert {m["source"] for m in by_id["evaluation"]["metrics"]} == {"report"}
    assert all("compare" in s for s in stage_catalog())
    assert compare_for("preprocessing") == {"kind": "data", "metrics": []}


def test_store_keeps_comparisons_per_project(tmp_path: Path) -> None:
    store = ComparisonStore(tmp_path)
    made = store.create("p1", "  Sweep ", "train", ["a", "b", "a"], ACTOR)
    assert made["name"] == "Sweep" and made["run_ids"] == ["a", "b"]
    assert [c["id"] for c in store.list("p1")] == [made["id"]] and store.list("p2") == []
    assert store.list("p1", kind="evaluate") == []
    with pytest.raises(ComparisonNotFoundError):
        store.get(made["id"], "p2")
    with pytest.raises(ComparisonError):
        store.create("p1", "x", "train", ["only"], ACTOR)
    store.delete(made["id"], "p1")
    with pytest.raises(ComparisonNotFoundError):
        store.get(made["id"], "p1")
    with pytest.raises(ComparisonNotFoundError):
        store.get("../../etc/passwd", "p1")


@pytest.mark.parametrize(
    "bad", ["../cmp_0123456789ab", "cmp_0123456789ab\n", "cmp_0123456789ab/../x", "/etc/passwd", ""]
)
def test_an_id_that_is_not_a_comparison_id_never_reaches_the_disk(tmp_path: Path, bad: str) -> None:
    store = ComparisonStore(tmp_path / "comparisons")
    (tmp_path / "cmp_0123456789ab.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ComparisonNotFoundError):
        store.get(bad, "p")
    with pytest.raises(ComparisonNotFoundError):
        store.delete(bad, "p")
    assert (tmp_path / "cmp_0123456789ab.json").exists()


def test_save_list_and_delete_a_comparison(client: TestClient) -> None:
    made = client.post("/api/v1/comparisons", json={"name": "LR sweep", "run_ids": ["t1", "t2"]})
    assert made.status_code == 201, made.text
    assert made.json()["kind"] == "train" and made.json()["name"] == "LR sweep"
    assert [c["id"] for c in client.get("/api/v1/comparisons").json()] == [made.json()["id"]]
    assert client.get("/api/v1/comparisons", params={"kind": "evaluate"}).json() == []
    assert client.delete(f"/api/v1/comparisons/{made.json()['id']}").status_code == 204
    assert client.delete(f"/api/v1/comparisons/{made.json()['id']}").status_code == 404


def test_an_experiment_is_saved_instead_of_runs(client: TestClient) -> None:
    made = client.post("/api/v1/comparisons", json={"name": "Wider?", "experiment_id": "exp_1"})
    assert made.status_code == 201, made.text
    assert (made.json()["experiment_id"], made.json()["run_ids"], made.json()["kind"]) == ("exp_1", [], "train")
    assert client.get("/api/v1/comparisons").json()[0]["experiment_id"] == "exp_1"
    assert client.post("/api/v1/comparisons", json={"name": "x", "experiment_id": "exp_2"}).status_code == 404
    both = {"name": "x", "experiment_id": "exp_1", "run_ids": ["t1", "t2"]}
    for body in (both, {"name": "x"}):
        refused = client.post("/api/v1/comparisons", json=body)
        assert refused.status_code == 422 and "either run_ids or an experiment_id" in refused.text


def test_runs_of_different_kinds_cannot_be_saved_together(client: TestClient) -> None:
    resp = client.post("/api/v1/comparisons", json={"name": "mixed", "run_ids": ["t1", "d1"]})
    assert resp.status_code == 422 and "different kinds" in resp.json()["detail"]
    assert client.get("/api/v1/comparisons").json() == []


def test_a_run_of_another_project_or_unknown_is_not_found(client: TestClient) -> None:
    assert client.post("/api/v1/comparisons", json={"name": "x", "run_ids": ["t1", "other"]}).status_code == 404
    assert client.post("/api/v1/comparisons", json={"name": "x", "run_ids": ["t1", "nope"]}).status_code == 404


def test_listed_runs_name_the_kind_of_each_step_without_changing_the_steps() -> None:
    import asyncio

    from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator

    steps = [{"node_id": "prep", "type": "preprocessing"}, {"node_id": "train", "type": "model_training"}]
    snapshot = {"execution_id": "x", "project_id": "default", "started_at": "2026-01-01T00:00:00", "steps": steps}

    class Fake:
        run_store = None

        def list_executions(self, limit: int, project_id: str | None = None) -> list[dict[str, Any]]:
            return [dict(snapshot)]  # a shallow copy, as the real list makes

    listed = asyncio.run(PipelineOrchestrator.list_executions_with_history(Fake(), limit=5, project_id="default"))
    assert listed[0]["compare_kind"] == "train"
    assert listed[0]["step_kinds"] == {"prep": "data", "train": "train"}
    assert steps == [{"node_id": "prep", "type": "preprocessing"}, {"node_id": "train", "type": "model_training"}]
