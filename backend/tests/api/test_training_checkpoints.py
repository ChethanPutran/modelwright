"""Checkpoint retention, promoting a checkpoint to a model version, and step resource samples (d21 "Checkpoints",
"FailedRun") over real stores in a temporary database."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from backend.api.routes import checkpoints as checkpoint_routes
from backend.api.routes import pipeline as pipeline_routes
from backend.api.routes import runs as run_routes
from backend.core.features.checkpoints import RetentionPolicy
from backend.core.features.checkpoints.apply import apply_retention
from backend.core.features.checkpoints.service import CheckpointService
from backend.core.features.checkpoints.store import ProjectSettingsStore
from backend.core.features.registry.store import RegistryStore
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.pipeline.step_resources import StepResourceStore
from backend.core.platform.config import settings
from backend.dependencies import controller as controller_deps
from backend.dependencies import ship, training

RUN = "00000000-0000-0000-0000-0000000000d1"
OTHER = {"X-Project-Id": "p_other"}
SERIES = [
    {"step": 10.0, "epoch": 1.0, "val_loss": 1.0, "val_accuracy": 0.6},
    {"step": 20.0, "epoch": 2.0, "val_loss": 0.7, "val_accuracy": 0.8},
    {"step": 30.0, "epoch": 3.0, "val_loss": 0.9, "val_accuracy": 0.7},
]


def _checkpoint(root: Path, step: int) -> None:
    folder = root / "checkpoints" / f"checkpoint-{step}"
    folder.mkdir(parents=True)
    (folder / "model.safetensors").write_bytes(b"w" * 100)
    (folder / "config.json").write_text("{}")
    (folder / "optimizer.pt").write_bytes(b"o" * 50)
    (folder / "rng_state.pth").write_bytes(b"r")
    (folder / "trainer_state.json").write_text(json.dumps({"epoch": step / 10, "global_step": step}))


def _step(out_dir: Path) -> dict[str, Any]:
    return {
        "node_id": "train",
        "name": "Train",
        "type": "model_training",
        "status": "failed",
        "outputs": {"model_path": str(out_dir)},
        "settings": {},
        "depends_on": [],
        "metric_series": SERIES,
    }


class StoreOrchestrator:
    def __init__(self, stores: dict[str, Any]) -> None:
        self.stores = stores

    @property
    def run_store(self) -> RunStore:
        store: RunStore = self.stores["runs"]
        return store

    async def execution_project(self, execution_id: Any) -> str | None:
        stored = await self.run_store.get(str(execution_id))
        return str(stored["project_id"]) if stored else None

    async def execution_snapshot(self, execution_id: str) -> dict[str, Any] | None:
        return await self.run_store.get(str(execution_id))

    async def list_executions_with_history(self, limit: int, project_id: str | None = None) -> list[dict[str, Any]]:
        return await self.run_store.list(limit=limit, project_id=project_id)


@pytest.fixture
def out_dir(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    (out / "tokenizer.json").parent.mkdir(parents=True)
    (out / "tokenizer.json").write_text("{}")
    for step in (10, 20, 30):
        _checkpoint(out, step)
    return out


@pytest.fixture
def stores() -> dict[str, Any]:
    return {}


@pytest.fixture
def client(
    tmp_path: Path, out_dir: Path, stores: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    url = f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"
    orchestrator = StoreOrchestrator(stores)
    monkeypatch.setattr(controller_deps, "get_orchestrator", lambda: orchestrator)
    monkeypatch.setattr(settings, "MODEL_STORAGE_PATH", tmp_path / "models")

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        stores["runs"] = RunStore(url)
        await stores["runs"].start()
        await stores["runs"].save(
            {
                "execution_id": RUN,
                "pipeline_name": "retina",
                "project_id": "default",
                "run_number": 1,
                "status": "failed",
                "started_at": "2026-12-18T10:00:00+00:00",
                "steps": [_step(out_dir)],
            }
        )
        stores["registry"] = RegistryStore(url)
        stores["settings"] = ProjectSettingsStore(url)
        stores["resources"] = StepResourceStore(url)
        yield
        for store in stores.values():
            await store.close()

    app = FastAPI(lifespan=lifespan)

    @app.middleware("http")
    async def project(request: Request, call_next: Any) -> Any:
        request.state.project_id = request.headers.get("X-Project-Id") or "default"
        return await call_next(request)

    class Controller:
        def __init__(self) -> None:
            self.orchestrator = orchestrator

    for module in (pipeline_routes, run_routes, checkpoint_routes):
        app.include_router(module.router, prefix="/api/v1")
    app.dependency_overrides[pipeline_routes.get_pipeline_controller] = Controller
    app.dependency_overrides[ship.get_run_store] = lambda: stores["runs"]
    app.dependency_overrides[ship.get_registry] = lambda: stores["registry"]
    app.dependency_overrides[training.get_checkpoint_service] = lambda: CheckpointService(stores["settings"])
    app.dependency_overrides[training.get_resource_store] = lambda: stores["resources"]
    with TestClient(app) as test_client:
        yield test_client


def test_retention_policy_is_per_project_and_validated(client: TestClient) -> None:
    default = client.get("/api/v1/checkpoints/retention").json()
    assert default == {
        "keep_best": 0,
        "metric": "val_loss",
        "mode": "min",
        "keep_last": False,
        "quota_bytes": None,
        "swept": None,
    }
    policy = {"keep_best": 2, "metric": "val_accuracy", "mode": "max", "keep_last": True, "quota_bytes": 5}
    saved = client.put("/api/v1/checkpoints/retention", json=policy)
    assert saved.status_code == 200 and saved.json() == {**policy, "quota_bytes": 5, "swept": None}
    assert client.get("/api/v1/checkpoints/retention").json()["keep_best"] == 2
    assert client.get("/api/v1/checkpoints/retention", headers=OTHER).json()["keep_best"] == 0
    assert client.put("/api/v1/checkpoints/retention", json={**policy, "metric": "f9"}).status_code == 400
    assert client.put("/api/v1/checkpoints/retention", json={**policy, "keep_best": 99}).status_code == 400


def test_retention_prunes_beyond_the_best_and_the_last_and_the_list_shows_it(client: TestClient, out_dir: Path) -> None:
    policy = RetentionPolicy(keep_best=1, metric="val_accuracy", mode="max", keep_last=True)
    pruned = apply_retention(out_dir, SERIES, policy, keep_newest=False)
    assert [p["id"] for p in pruned] == ["ck_10"]  # ck_20 is the best, ck_30 the last
    assert sorted(p.name for p in (out_dir / "checkpoints").iterdir()) == [
        "checkpoint-20",
        "checkpoint-30",
        "retention.json",
    ]
    client.put("/api/v1/checkpoints/retention", json={**policy.to_dict(), "quota_bytes": None})
    listing = client.get(f"/api/v1/pipelines/executions/{RUN}/checkpoints").json()
    assert [(c["id"], c["state"]) for c in listing["items"]] == [
        ("ck_30", "kept"),
        ("ck_20", "kept"),
        ("ck_10", "pruned"),
    ]
    assert listing["best_checkpoint_id"] == "ck_20" and listing["metric"] == "val_accuracy"
    retention = listing["retention"]
    assert retention["pruned"] == 1 and retention["freed_bytes"] > 0 and retention["kept"] == 2
    assert retention["policy_label"] == "best 1 by val_accuracy + last"
    # While training, the newest checkpoint is kept even when the policy would not keep it.
    only_best = RetentionPolicy(keep_best=1, metric="val_accuracy", mode="max", keep_last=False)
    assert apply_retention(out_dir, SERIES, only_best, keep_newest=True) == []
    assert [p["id"] for p in apply_retention(out_dir, SERIES, only_best, keep_newest=False)] == ["ck_30"]


def test_promote_copies_the_weights_registers_a_version_and_records_lineage(
    client: TestClient, stores: dict[str, Any], tmp_path: Path
) -> None:
    created = client.portal.call(stores["registry"].create_model, "default", "retina", "text_generation", None, "ada")
    assert created["name"] == "retina"
    url = f"/api/v1/pipelines/executions/{RUN}/checkpoints/ck_20/promote"
    response = client.post(url, json={"model_name": "retina", "note": "best epoch"})
    assert response.status_code == 201, response.text
    version = response.json()
    assert version["version"] == 1
    copy = tmp_path / "models" / "promoted" / RUN / "train" / "ck_20"
    assert sorted(p.name for p in copy.iterdir()) == ["config.json", "model.safetensors", "tokenizer.json"]
    lineage = client.portal.call(stores["runs"].lineage, str(copy), "default", "up", 2)
    assert any(e["relation"] == "promoted" for e in lineage["edges"])
    # Saving the run again keeps the promotion edge.
    run = client.portal.call(stores["runs"].get, RUN)
    client.portal.call(stores["runs"].save, run)
    assert client.portal.call(stores["runs"].lineage, str(copy), "default", "up", 2)["edges"]
    assert client.post(url.replace("ck_20", "ck_99"), json={"model_name": "retina"}).status_code == 404
    assert client.post(url, json={"model_name": "nope"}).status_code == 404
    assert client.post(url, json={"model_name": "retina"}, headers=OTHER).status_code == 404


def test_resources_serve_the_steps_samples_with_markers(client: TestClient, stores: dict[str, Any]) -> None:
    start = datetime(2026, 12, 18, 10, 0, tzinfo=UTC)
    for i, step in enumerate((None, 10.0, 20.0, 30.0)):
        sample = {"step": step, "gpu_memory_gb": None, "gpu_util": None, "cpu_percent": 50.0, "ram_gb": 1.5 + i}
        client.portal.call(stores["resources"].add, RUN, "train", start + timedelta(seconds=5 * i), sample)
    usage = client.get(f"/api/v1/pipelines/executions/{RUN}/nodes/train/resources").json()
    assert usage["node_id"] == "train" and len(usage["samples"]) == 4
    assert usage["samples"][1]["step"] == 10 and usage["samples"][3]["ram_gb"] == 4.5
    labels = [m["label"] for m in usage["markers"]]
    assert labels == ["start", "epoch 1", "epoch 2", "epoch 3", "failed at step 30"]
    assert usage["steps_total"] is None  # the step did not complete
    assert client.get(f"/api/v1/pipelines/executions/{RUN}/nodes/nope/resources").status_code == 404
    assert client.get(f"/api/v1/pipelines/executions/{RUN}/nodes/train/resources", headers=OTHER).status_code == 404


def test_promoting_a_graph_checkpoint_registers_a_servable_graph_model(
    client: TestClient, stores: dict[str, Any], tmp_path: Path
) -> None:
    """ISS-0137: the checkpoint is exported with the step's finished model folder and its own weights."""
    import copy as copy_module

    import numpy as np
    import pandas as pd

    from backend.core.engines.ml.runtime import graph_runtime
    from backend.core.engines.model_studio.templates import get_template
    from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph

    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 16)).astype(np.float32)
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(16)])
    frame["price"] = x[:, 0] * 2.0 - x[:, 1]
    frame.to_csv(tmp_path / "d.csv", index=False)
    template = get_template("mlp_regressor")
    assert template is not None
    graph_out = tmp_path / "graph-out"
    train_graph(
        GraphTrainingParams(
            package=copy_module.deepcopy(template["package"]), dataset_path=str(tmp_path / "d.csv"),
            output_dir=str(graph_out), batch_size=32, num_epochs=3, early_stopping_patience=0,
            keep_epoch_checkpoints=True,
        )
    )
    run_id = "00000000-0000-0000-0000-0000000000d2"
    step = {
        **_step(graph_out),
        "status": "completed",
        "metric_series": [{"step": 5.0 * n, "epoch": float(n), "val_loss": 1.0 / n} for n in (1, 2, 3)],
    }
    client.portal.call(
        stores["runs"].save,
        {"execution_id": run_id, "pipeline_name": "prices", "project_id": "default", "run_number": 2,
         "status": "completed", "started_at": "2026-12-21T10:00:00+00:00", "steps": [step]},
    )
    client.portal.call(stores["registry"].create_model, "default", "prices", "tabular_regression", None, "ada")
    response = client.post(
        f"/api/v1/pipelines/executions/{run_id}/checkpoints/ck_10/promote", json={"model_name": "prices"}
    )
    assert response.status_code == 201, response.text
    exported = tmp_path / "models" / "promoted" / run_id / "train" / "ck_10"
    assert graph_runtime.is_graph_model(exported)
    assert (exported / graph_runtime.WEIGHTS_FILE).is_file() and not (exported / "checkpoints").exists()


def test_saving_a_policy_can_prune_the_checkpoints_of_finished_runs(client: TestClient, out_dir: Path) -> None:
    policy = {"keep_best": 1, "metric": "val_accuracy", "mode": "max", "keep_last": False}
    # Without the flag only later runs are affected.
    assert client.put("/api/v1/checkpoints/retention", json=policy).json()["swept"] is None
    assert len(list((out_dir / "checkpoints").glob("checkpoint-*"))) == 3
    saved = client.put("/api/v1/checkpoints/retention", params={"apply_to_existing": True}, json=policy).json()
    # The run failed, so its newest checkpoint (the one it resumes from) stays next to the best one.
    assert sorted(p.name for p in (out_dir / "checkpoints").glob("checkpoint-*")) == ["checkpoint-20", "checkpoint-30"]
    assert saved["swept"]["steps"] == 1 and saved["swept"]["checkpoints"] == 1 and saved["swept"]["freed_bytes"] > 0
    listing = client.get(f"/api/v1/pipelines/executions/{RUN}/checkpoints").json()
    assert listing["retention"]["pruned"] == 1
    # Another project's runs are not touched.
    other = client.put("/api/v1/checkpoints/retention", params={"apply_to_existing": True}, json=policy, headers=OTHER)
    assert other.json()["swept"] == {"steps": 0, "checkpoints": 0, "freed_bytes": 0}


def test_a_running_step_is_never_swept_and_usage_adds_up_the_project(
    client: TestClient, stores: dict[str, Any], out_dir: Path, tmp_path: Path
) -> None:
    other_out = tmp_path / "other"
    for step in (10, 20):
        _checkpoint(other_out, step)
    live = {**_step(other_out), "status": "running"}
    run = {
        "execution_id": RUN[:-1] + "2",
        "pipeline_name": "retina",
        "project_id": "default",
        "run_number": 2,
        "status": "running",
        "started_at": "2026-12-18T11:00:00+00:00",
        "steps": [live],
    }
    client.portal.call(stores["runs"].save, run)
    one_run = client.get(f"/api/v1/pipelines/executions/{RUN}/checkpoints").json()
    assert one_run["storage_used_bytes"] > 0 and one_run["project_used_bytes"] > one_run["storage_used_bytes"]
    policy = {"keep_best": 0, "metric": "val_loss", "mode": "min", "keep_last": False}
    swept = client.put("/api/v1/checkpoints/retention", params={"apply_to_existing": True}, json=policy).json()["swept"]
    assert swept["checkpoints"] == 2  # the failed run keeps only its newest; the running step is untouched
    assert len(list((other_out / "checkpoints").glob("checkpoint-*"))) == 2

class _FakeS3:
    """The calls ``S3ArtifactStore.put`` makes, in memory; ``fail`` makes uploads raise."""

    def __init__(self, fail: bool = False) -> None:
        self.keys: list[str] = []
        self.fail = fail

    def head_bucket(self, Bucket: str) -> None:
        return None

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        if self.fail:
            raise OSError("connection refused")
        self.keys.append(key)

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str = "") -> None:
        self.keys.append(Key)


def _use_s3(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, client: _FakeS3) -> None:
    from backend.core.platform.storage import artifact_store

    monkeypatch.setattr(artifact_store, "_STORE", artifact_store.S3ArtifactStore(client, "bucket", tmp_path / "cache"))


def test_promote_uploads_the_copy_to_the_artifact_store_and_links_it(
    client: TestClient, stores: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s3 = _FakeS3()
    _use_s3(monkeypatch, tmp_path, s3)
    client.portal.call(stores["registry"].create_model, "default", "retina", "text_generation", None, "ada")
    response = client.post(
        f"/api/v1/pipelines/executions/{RUN}/checkpoints/ck_20/promote", json={"model_name": "retina"}
    )
    assert response.status_code == 201, response.text
    prefix = f"promoted/{RUN}/train/ck_20"
    files = ("config.json", "model.safetensors", "tokenizer.json", "MANIFEST.json")
    assert sorted(s3.keys) == sorted(f"{prefix}/{name}" for name in files)
    # The version keeps the local copy (the registry and deployment screens read it); lineage also names the upload.
    copy = tmp_path / "models" / "promoted" / RUN / "train" / "ck_20"
    assert response.json()["model_uri"] == str(copy)
    lineage = client.portal.call(stores["runs"].lineage, str(copy), "default", "up", 2)
    checkpoint = next(e["src"] for e in lineage["edges"] if e["relation"] == "promoted")
    downstream = client.portal.call(stores["runs"].lineage, checkpoint, "default", "down", 1)
    assert f"s3://bucket/{prefix}" in {e["dst"] for e in downstream["edges"]}


def test_promote_registers_nothing_when_the_upload_fails(
    client: TestClient, stores: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_s3(monkeypatch, tmp_path, _FakeS3(fail=True))
    client.portal.call(stores["registry"].create_model, "default", "retina", "text_generation", None, "ada")
    response = client.post(
        f"/api/v1/pipelines/executions/{RUN}/checkpoints/ck_20/promote", json={"model_name": "retina"}
    )
    assert response.status_code == 503 and "artifact store" in response.json()["detail"]
    assert client.portal.call(stores["registry"].get_model, "default", "retina")["versions"] == []


def test_the_quota_is_saved_with_the_policy_cleared_with_null_and_validated(client: TestClient) -> None:
    policy = {"keep_best": 2, "metric": "val_accuracy", "mode": "max", "keep_last": True}
    url = "/api/v1/checkpoints/retention"
    assert client.put(url, json={**policy, "quota_bytes": 1000}).json()["quota_bytes"] == 1000
    assert client.get(url).json()["quota_bytes"] == 1000
    assert client.get(url, headers=OTHER).json()["quota_bytes"] is None
    assert client.put(url, json={**policy, "quota_bytes": 0}).status_code == 400
    assert client.put(url, json={**policy, "quota_bytes": 2**60}).status_code == 400
    listing = client.get(f"/api/v1/pipelines/executions/{RUN}/checkpoints").json()
    assert listing["project_quota_bytes"] == 1000 and listing["retention"]["policy"]["quota_bytes"] == 1000
    assert client.put(url, json={**policy, "quota_bytes": None}).json()["quota_bytes"] is None
    assert client.get(url).json()["keep_best"] == 2


def test_saving_over_the_quota_deletes_the_oldest_finished_checkpoints_but_not_the_resume_point(
    client: TestClient, stores: dict[str, Any], out_dir: Path, tmp_path: Path
) -> None:
    done_out = tmp_path / "done"
    for step in (10, 20):
        _checkpoint(done_out, step)
    done = {"execution_id": RUN[:-1] + "3", "pipeline_name": "retina", "project_id": "default", "run_number": 3,
            "status": "completed", "started_at": "2026-12-19T11:00:00+00:00",
            "steps": [{**_step(done_out), "status": "completed"}]}
    client.portal.call(stores["runs"].save, done)
    used = client.get(f"/api/v1/pipelines/executions/{RUN}/checkpoints").json()["project_used_bytes"]
    policy = {"keep_best": 5, "metric": "val_loss", "mode": "min", "keep_last": True}
    # Room for one checkpoint fewer than there are: the oldest one goes.
    quota = used - 100
    saved = client.put(
        "/api/v1/checkpoints/retention", params={"apply_to_existing": True}, json={**policy, "quota_bytes": quota}
    ).json()
    assert saved["swept"]["checkpoints"] >= 1 and saved["swept"]["freed_bytes"] >= 100
    remaining = client.get(f"/api/v1/pipelines/executions/{RUN}/checkpoints").json()["project_used_bytes"]
    assert remaining <= quota
    # The failed run's newest checkpoint is its resume point; it survives even a tiny quota.
    client.put("/api/v1/checkpoints/retention", params={"apply_to_existing": True}, json={**policy, "quota_bytes": 1})
    assert (out_dir / "checkpoints" / "checkpoint-30").is_dir()
    assert not (done_out / "checkpoints").exists() or not list((done_out / "checkpoints").glob("checkpoint-*"))


def test_a_step_ending_over_the_quota_prunes_the_oldest_checkpoints(
    client: TestClient, out_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.features.checkpoints.enforce import enforce_project_quota
    from backend.core.features.checkpoints.store import reset_project_settings_store

    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    client.portal.call(reset_project_settings_store)
    policy = {"keep_best": 5, "metric": "val_loss", "mode": "min", "keep_last": True}
    client.put("/api/v1/checkpoints/retention", json={**policy, "quota_bytes": 1})
    assert len(list((out_dir / "checkpoints").glob("checkpoint-*"))) == 3  # saving alone deletes nothing
    client.portal.call(enforce_project_quota, "default")
    assert [p.name for p in (out_dir / "checkpoints").glob("checkpoint-*")] == ["checkpoint-30"]
    client.portal.call(enforce_project_quota, "p_other")  # another project, no quota: a no-op
    client.portal.call(reset_project_settings_store)


def test_a_run_lists_and_serves_the_pictures_its_model_made(
    client: TestClient, out_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    from backend.core.engines.ml.runtime.pictures import save_pictures

    monkeypatch.setattr(run_routes, "allowed_input_roots", lambda: [out_dir.parent])
    url = f"/api/v1/pipelines/executions/{RUN}/pictures"
    assert client.get(url).json() == {"pictures": []}
    for step in (600, 1200):
        save_pictures(torch.zeros(4, 3, 8, 8), out_dir, step)
    found = client.get(url).json()["pictures"]
    assert [(p["node_id"], p["step_name"], p["step"]) for p in found] == [("train", "Train", 600), ("train", "Train", 1200)]
    picture = client.get(found[0]["content_url"])
    assert picture.status_code == 200 and picture.content.startswith(b"\x89PNG")
    assert picture.headers["content-type"] == "image/png"

    assert client.get(f"{url}/train/601").status_code == 404
    assert client.get(f"{url}/other/600").status_code == 404
    assert client.get(url, headers=OTHER).status_code == 404
    assert client.get(found[0]["content_url"], headers=OTHER).status_code == 404
    monkeypatch.setattr(run_routes, "allowed_input_roots", lambda: [out_dir / "elsewhere"])
    assert client.get(url).json() == {"pictures": []}
    assert client.get(found[0]["content_url"]).status_code == 404


def test_a_run_lists_and_serves_the_sounds_its_model_made(
    client: TestClient, out_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    from backend.core.engines.ml.runtime.pictures import save_preview

    monkeypatch.setattr(run_routes, "allowed_input_roots", lambda: [out_dir.parent])
    save_preview(torch.zeros(2, 1, 16, 20), out_dir, 600, sound=True)
    save_preview(torch.zeros(2, 1, 16, 20), out_dir, 1200)
    found = client.get(f"/api/v1/pipelines/executions/{RUN}/pictures").json()["pictures"]
    assert [bool(p["sound_url"]) for p in found] == [True, False]
    assert client.get(found[0]["content_url"]).content.startswith(b"\x89PNG")
    sound = client.get(found[0]["sound_url"])
    assert sound.status_code == 200 and sound.content.startswith(b"RIFF") and sound.headers["content-type"] == "audio/wav"
    assert client.get(found[0]["sound_url"], headers=OTHER).status_code == 404
    assert client.get(found[0]["sound_url"].replace("600", "1200")).status_code == 404


def test_a_run_lists_and_serves_what_its_plugin_steps_show(
    client: TestClient, tmp_path: Path, stores: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "stages" / "rollout"
    (folder / "frames").mkdir(parents=True)
    (folder / "frames" / "0.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (folder / "notes.png").write_bytes(b"\x89PNG\r\n\x1a\n")  # written, but no view shows it
    (tmp_path / "stages" / "other.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    views = [
        {"viewer": "chart", "title": "Return", "series": [{"name": "return", "points": [[1, 0.5]]}]},
        {"viewer": "episode", "title": "Last", "steps": [{"frame": "frames/0.png", "action": "right", "reward": 1.0}]},
    ]
    run = "00000000-0000-0000-0000-0000000000d2"
    step = {"node_id": "rollout", "name": "Roll out", "type": "plugin_stage", "status": "completed",
            "views": views, "views_dir": str(folder)}  # fmt: skip
    snapshot = {"execution_id": run, "pipeline_name": "corridor", "project_id": "default", "run_number": 2,
                "status": "completed", "started_at": "2026-12-28T10:00:00+00:00", "steps": [step]}  # fmt: skip
    client.portal.call(stores["runs"].save, snapshot)
    monkeypatch.setattr(run_routes, "allowed_input_roots", lambda: [tmp_path])
    url = f"/api/v1/pipelines/executions/{run}/views"
    found = client.get(url).json()
    assert found["viewers"]["episode"] == "Episode replay"
    [shown] = found["steps"]
    assert shown["node_id"] == "rollout" and [v["viewer"] for v in shown["views"]] == ["chart", "episode"]
    frame_url = shown["views"][1]["steps"][0]["frame_url"]
    frame = client.get(frame_url)
    assert frame.status_code == 200 and frame.headers["content-type"] == "image/png"
    assert client.get(f"{url}/rollout/files/notes.png").status_code == 404  # only files its views name
    assert client.get(f"{url}/rollout/files/..%2Fother.png").status_code == 404
    assert client.get(f"{url}/other/files/frames/0.png").status_code == 404
    assert client.get(frame_url, headers=OTHER).status_code == 404
    assert client.get(f"/api/v1/pipelines/executions/{RUN}/views").json()["steps"] == []
    monkeypatch.setattr(run_routes, "allowed_input_roots", lambda: [tmp_path / "elsewhere"])
    assert client.get(frame_url).status_code == 404
