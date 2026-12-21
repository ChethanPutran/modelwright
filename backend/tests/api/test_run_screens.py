"""The run screens' routes (d21 "Runs", "Lineage", "FailedRun", "Checkpoints") over a real run store."""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient

from backend.api.routes import datasets as dataset_routes
from backend.api.routes import pipeline as pipeline_routes
from backend.api.routes import runs as run_routes
from backend.controllers import recipe_controller
from backend.controllers.dataset_controller import DatasetController
from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.training.recipes import RecipeStore
from backend.core.pipeline.engine.run_store import RunStore
from backend.dependencies import controller as controller_deps

RUN_A = "00000000-0000-0000-0000-0000000000a1"  # first run of 'retina', completed
RUN_B = "00000000-0000-0000-0000-0000000000a2"  # second run of 'retina', training failed
RUN_C = "00000000-0000-0000-0000-0000000000c1"  # a run of another project
RUN_D = "00000000-0000-0000-0000-0000000000d1"  # a run that recorded input hashes and its environment (ISS-0093)
DATA_SHA = "ab" * 32
ENVIRONMENT = {
    "code_version": "0123456789abcdef0123456789abcdef01234567",
    "code_version_source": "git",
    "python": "3.12.7",
    "packages": {"torch": "2.5.1", "transformers": "4.47.0", "peft": None, "numpy": "2.2.0"},
    "device": "cuda",
    "gpu_name": "NVIDIA GeForce RTX 4090",
    "gpu_count": 1,
    "cuda_version": "12.4",
    "captured_at": "2026-12-18T12:00:00+00:00",
}


class StoreOrchestrator:
    """The orchestrator calls the run routes make, answered from a real run store (nothing runs in memory)."""

    def __init__(self, store: RunStore) -> None:
        self.run_store = store

    async def execution_project(self, execution_id: Any) -> str | None:
        stored = await self.run_store.get(str(execution_id))
        return str(stored["project_id"]) if stored else None

    async def execution_snapshot(self, execution_id: str) -> dict[str, Any] | None:
        return await self.run_store.get(str(execution_id))

    async def list_executions_with_history(
        self, limit: int = 20, project_id: str | None = None
    ) -> list[dict[str, Any]]:
        return await self.run_store.list(limit, project_id=project_id)

    async def lineage(self, uri: str, project_id: str | None, direction: str, depth: int) -> dict[str, Any]:
        return await self.run_store.lineage(uri, project_id, direction, depth)


def _train_step(status: str, out_dir: Path, *, error: str | None = None) -> dict[str, Any]:
    series = [
        {"step": 10.0, "epoch": 1.0, "train_loss": 1.2, "val_loss": 1.1, "val_accuracy": 0.6},
        {"step": 20.0, "epoch": 2.0, "train_loss": 0.9, "val_loss": 0.8, "val_accuracy": 0.7},
        {"step": 30.0, "epoch": 3.0, "train_loss": 0.8, "val_loss": 0.85, "val_accuracy": 0.68},
    ]
    return {
        "node_id": "train",
        "name": "Train",
        "type": "model_training",
        "status": status,
        "started_at": "2026-12-18T10:00:00+00:00",
        "ended_at": "2026-12-18T10:03:20+00:00",
        "progress": 100 if status == "completed" else 40,
        "summary": "gpt model, 1,000 params",
        "error": error,
        "settings": {"seed": 7, "num_epochs": 3, "learning_rate": 0.001, "batch_size": 8, "save_total_limit": 2},
        "outputs": {"model_path": str(out_dir)},
        "depends_on": [],
        "metric_series": series,
    }


def _snapshot(
    run_id: str, number: int, project: str, started: str, step: dict[str, Any], status: str
) -> dict[str, Any]:
    return {
        "execution_id": run_id,
        "pipeline_name": "retina",
        "project_id": project,
        "run_number": number,
        "status": status,
        "started_at": started,
        "ended_at": "2026-12-18T10:05:00+00:00",
        "error": step.get("error"),
        "steps": [step],
    }


def _checkpoint(root: Path, step: int, epoch: float) -> None:
    folder = root / "checkpoints" / f"checkpoint-{step}"
    folder.mkdir(parents=True)
    (folder / "model.safetensors").write_bytes(b"w" * 100)
    (folder / "optimizer.pt").write_bytes(b"o" * 50)
    (folder / "trainer_state.json").write_text(json.dumps({"epoch": epoch, "global_step": step}))


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    store = RunStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    out_a, out_b = tmp_path / "out-a", tmp_path / "out-b"
    out_a.mkdir()
    _checkpoint(out_b, 10, 1.0)
    _checkpoint(out_b, 20, 2.0)

    async def fill() -> None:
        await store.start()
        await store.save(
            _snapshot(RUN_A, 1, "default", "2026-12-18T09:00:00+00:00", _train_step("completed", out_a), "completed")
        )
        failed = _train_step("failed", out_b, error="CUDA out of memory: tried to allocate 2 GiB")
        await store.save(_snapshot(RUN_B, 2, "default", "2026-12-18T10:00:00+00:00", failed, "failed"))
        await store.save(
            _snapshot(RUN_C, 1, "p_other", "2026-12-18T11:00:00+00:00", _train_step("completed", out_a), "completed")
        )
        pinned = _train_step("completed", out_a)
        data = str(tmp_path / "data" / "train.jsonl")
        pinned["input_hashes"] = {
            "dataset_config.dataset_path": {"kind": "data", "path": data, "sha256": DATA_SHA}
        }
        hashed = _snapshot(RUN_D, 1, "p_repro", "2026-12-18T12:00:00+00:00", pinned, "completed")
        await store.save({**hashed, "pipeline_name": "pinned", "environment": ENVIRONMENT})
        await store.append_log(RUN_B, "epoch 2 done", node_id="train")
        await store.append_log(RUN_B, "torch.OutOfMemoryError: CUDA out of memory", level="error", node_id="train")

    asyncio.run(fill())
    orchestrator = StoreOrchestrator(store)

    class Controller:
        def __init__(self) -> None:
            self.orchestrator = orchestrator

    monkeypatch.setattr(controller_deps, "get_orchestrator", lambda: orchestrator)
    monkeypatch.setattr(dataset_routes, "_controller", DatasetController(DatasetStore(tmp_path / "uploads", 2**20)))
    monkeypatch.setattr(
        recipe_controller, "_controller", recipe_controller.RecipeController(RecipeStore(tmp_path / "r"))
    )
    monkeypatch.setattr(run_routes, "allowed_input_roots", lambda: [tmp_path])

    app = FastAPI()

    @app.middleware("http")
    async def project_header(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.project_id = request.headers.get("X-Project-Id") or "default"
        return await call_next(request)

    app.include_router(pipeline_routes.router, prefix="/api/v1")
    app.include_router(run_routes.router, prefix="/api/v1")
    app.dependency_overrides[pipeline_routes.get_pipeline_controller] = Controller
    with TestClient(app) as test_client:
        yield test_client
    asyncio.run(store.close())


def _get(client: TestClient, path: str, project: str | None = None, **params: Any) -> Any:
    headers = {"X-Project-Id": project} if project else {}
    return client.get(f"/api/v1/pipelines/executions/{path}", headers=headers, params=params)


def test_run_detail_has_number_previous_run_seed_and_epochs(client: TestClient) -> None:
    detail = _get(client, RUN_B).json()
    assert detail["number"] == 2 and detail["status"] == "failed" and detail["seed"] == 7
    assert detail["previous_execution_id"] == RUN_A and detail["previous_number"] == 1
    assert detail["origin"]["kind"] == "pipeline" and detail["started_by"] is None and detail["machine"] is None
    step = detail["steps"][0]
    assert step["type"] == "model_training" and step["epoch"] == 3 and step["epochs_total"] == 3
    assert _get(client, RUN_A).json()["previous_execution_id"] is None


def test_runs_of_another_project_and_unknown_runs_are_not_found(client: TestClient) -> None:
    for path in (RUN_C, f"{RUN_C}/record", f"{RUN_C}/failure", f"{RUN_C}/checkpoints", "no-such-run"):
        assert _get(client, path).status_code == 404, path
    assert _get(client, RUN_C, project="p_other").status_code == 200
    assert _get(client, f"{RUN_A}/compare", other=RUN_C).status_code == 404


def test_failure_names_the_error_and_ends_with_the_steps_last_lines(client: TestClient) -> None:
    failure = _get(client, f"{RUN_B}/failure").json()
    assert failure["node_id"] == "train" and failure["error_type"] == "torch.OutOfMemoryError"
    assert failure["title"].startswith("CUDA out of memory")
    assert failure["failed_at"] == {"epoch": 3, "step": 30, "elapsed_seconds": 200}
    assert [e["message"] for e in failure["log_excerpt"]][-1] == "torch.OutOfMemoryError: CUDA out of memory"
    assert failure["run"]["number"] == 2 and failure["run"]["steps"][0]["status"] == "failed"
    assert failure["explanation"] is None and failure["machine"] == []
    assert _get(client, f"{RUN_B}/nodes/train/failure").json()["node_id"] == "train"
    assert _get(client, f"{RUN_A}/failure").status_code == 404  # nothing failed
    assert _get(client, f"{RUN_A}/nodes/train/failure").status_code == 409


def test_record_checks_what_is_still_on_disk_and_does_not_claim_pinned_inputs(client: TestClient) -> None:
    record = _get(client, f"{RUN_A}/record").json()
    checks = {c["id"]: c["status"] for c in record["checks"]}
    assert checks == {
        "inputs_pinned": "good",  # the run read no outside input, so there is nothing unpinned
        "artifacts_stored": "good",
        "seed_recorded": "good",
        "environment_recorded": "warning",  # stored before environments were recorded
    }
    assert record["seeds"] == [{"name": "global", "label": "global", "value": "7"}]
    assert record["hardware"] is None and record["deterministic"] is None and record["reruns"] == []
    assert record["software"] == []


def test_record_lists_input_hashes_and_the_environment(client: TestClient, tmp_path: Path) -> None:
    record = _get(client, f"{RUN_D}/record", project="p_repro").json()
    data = str(tmp_path / "data" / "train.jsonl")
    assert record["inputs"] == [
        {"kind": "path", "label": "train.jsonl", "ref": data, "sha256": DATA_SHA},
        {"kind": "code_commit", "label": "0123456", "ref": ENVIRONMENT["code_version"], "sha256": None},
    ]
    assert record["hardware"] == "1× NVIDIA GeForce RTX 4090 · CUDA 12.4"
    assert [(v["name"], v["value"]) for v in record["software"]] == [
        ("python", "3.12.7"),
        ("torch", "2.5.1"),
        ("transformers", "4.47.0"),
        ("numpy", "2.2.0"),
        ("cuda", "12.4"),
    ]
    checks = {c["id"]: c for c in record["checks"]}
    assert checks["inputs_pinned"]["status"] == "good" and checks["environment_recorded"]["status"] == "good"
    assert checks["environment_recorded"]["detail"] == "Python 3.12.7 · torch 2.5.1 · CUDA 12.4 · NVIDIA GeForce RTX 4090"


def test_compare_diffs_final_metrics_within_tolerance(client: TestClient) -> None:
    comparison = _get(client, f"{RUN_A}/compare", other=RUN_B).json()
    assert comparison["run_number"] == 1 and comparison["other_run_number"] == 2
    assert {m["name"]: m["diff"] for m in comparison["metrics"]}["val_accuracy"] == 0.0
    assert comparison["matched"] is True
    strict = _get(client, f"{RUN_A}/compare", other=RUN_B, tolerance=0).json()
    assert strict["matched"] is True  # identical series: every diff is 0


def test_checkpoints_lists_the_folders_on_disk_and_ranks_them(client: TestClient) -> None:
    listing = _get(client, f"{RUN_B}/checkpoints").json()
    assert [c["step"] for c in listing["items"]] == [20, 10]
    assert listing["items"][0]["is_last"] and listing["items"][0]["epoch"] == 2
    assert listing["metric"] == "val_accuracy" and listing["best_checkpoint_id"] == "ck_20"
    assert listing["items"][0]["metrics"]["val_accuracy"] == 0.7
    assert listing["metric_history"] == [[1.0, 0.6], [2.0, 0.7], [3.0, 0.68]]  # by epoch, not by step (10, 20, 30)
    retention = listing["retention"]
    assert retention["kept"] == 2 and retention["kept_bytes"] > 0 and retention["pruned"] == 0  # none pruned yet
    assert retention["includes"] == ["optimizer", "weights"]
    assert listing["promote_target"] is None and listing["project_used_bytes"] >= retention["kept_bytes"]
    assert _get(client, f"{RUN_A}/checkpoints").json()["items"] == []


def test_latest_checkpoints_mean_the_projects_newest_run_with_training(client: TestClient) -> None:
    assert _get(client, "latest/checkpoints").json()["execution_id"] == RUN_B
    assert _get(client, "latest/checkpoints", project="p_other").json()["execution_id"] == RUN_C
    assert _get(client, "latest/checkpoints", project="empty").status_code == 404


def test_audit_bundle_holds_the_record_log_and_hashes(client: TestClient) -> None:
    response = _get(client, f"{RUN_B}/audit-bundle")
    assert response.status_code == 200 and response.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        names = set(archive.namelist())
        assert {"run.json", "record.json", "metrics.json", "lineage.json", "logs.txt", "hashes.json"} <= names
        hashes = json.loads(archive.read("hashes.json"))
        assert set(hashes) == names - {"hashes.json"}
        assert "OutOfMemoryError" in archive.read("logs.txt").decode()
    with_files = _get(client, f"{RUN_B}/audit-bundle", include_artifacts="true")
    with zipfile.ZipFile(io.BytesIO(with_files.content)) as archive:
        assert any(n.startswith("artifacts/out-b/checkpoints/") for n in archive.namelist())


def test_a_paused_run_validates_against_the_run_detail_contract() -> None:
    """ISS-0252: the engine reports ``control`` as the string 'paused'; the contract wanted a dict, so the run's detail
    answered 500 while the run was paused."""
    from backend.api.schemas.runs import RunDetail

    assert RunDetail.model_validate({**RunDetail.EXAMPLE, "control": "paused"}).control == "paused"


def test_a_graph_checkpoint_without_a_finished_model_folder_is_not_offered_for_promotion(tmp_path: Path) -> None:
    from backend.core.pipeline.engine.run_insights import scan_checkpoints

    (tmp_path / "checkpoints" / "checkpoint-10").mkdir(parents=True)
    (tmp_path / "checkpoints" / "checkpoint-10" / "trainer_state.json").write_text("{}")
    (tmp_path / "checkpoint.pt").write_bytes(b"x")
    step = {"outputs": {"model_path": str(tmp_path)}, "type": "model_training"}
    by_id = {c["id"]: c["promotable"] for c in scan_checkpoints(step)}
    assert by_id == {"ck_10": True, "ck_graph": False}
