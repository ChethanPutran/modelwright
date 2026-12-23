"""The /data-pipelines routes (d21 "DataPipeline") over real stores in a temporary runtime folder."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from data_pipelines.test_engine import edges, image_document, image_folder, node, upload_folder
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient

from backend.api.routes import data_pipelines as routes
from backend.api.routes import pipeline as pipeline_routes
from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines import DataPipelineService, PreviewStore
from backend.core.features.workspace import store as workspace_store
from backend.core.platform.config import settings
from backend.core.tenancy.identity import auth
from backend.dependencies import data_pipelines as deps


class FakeController:
    """Records the build configs it was asked to start."""

    def __init__(self) -> None:
        self.started: list[Any] = []

    async def add_job(self, *, config: Any, user_id: str | None = None) -> dict[str, Any]:
        self.started.append(config)
        return {"job_id": "job-1", "execution_id": "ex-1"}


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, DatasetStore, FakeController]]:
    asyncio.run(workspace_store.reset_workspace_store())
    url = f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"
    monkeypatch.setattr(settings, "RUN_STORE_URL", url)
    monkeypatch.setattr(settings, "RUNTIME_PATH", str(tmp_path))
    datasets = DatasetStore(tmp_path / "uploads", 2**22)
    previews = PreviewStore(url)
    service = DataPipelineService(workspace_store.get_workspace_store(), previews, datasets, tmp_path / "previews")
    controller = FakeController()
    app = FastAPI()

    @app.middleware("http")
    async def project_header(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.project_id = request.headers.get("X-Project-Id") or "default"
        return await call_next(request)

    app.include_router(routes.router, prefix="/api/v1")
    app.include_router(pipeline_routes.router, prefix="/api/v1")
    app.dependency_overrides[deps.get_data_pipeline_service] = lambda: service
    app.dependency_overrides[deps.get_data_pipeline_controller] = lambda: controller
    with TestClient(app) as client:
        yield client, datasets, controller
    asyncio.run(previews.close())
    asyncio.run(workspace_store.reset_workspace_store())


def _create(client: TestClient, document: dict[str, Any], project: str = "default") -> dict[str, Any]:
    response = client.post(
        "/api/v1/data-pipelines", json={"name": "prep", "document": document}, headers={"X-Project-Id": project}
    )
    assert response.status_code == 201, response.text
    body: dict[str, Any] = response.json()
    return body


def test_the_step_catalog_is_served(env: Any) -> None:
    client, _, _ = env
    steps = client.get("/api/v1/data-pipelines/steps").json()
    assert {"image_folder", "augment", "filter_rows", "split", "write_dataset"} <= {s["id"] for s in steps}


def test_create_list_update_with_conflicts_yaml_and_delete(env: Any, tmp_path: Path) -> None:
    client, datasets, _ = env
    dataset_id = upload_folder(datasets, image_folder(tmp_path / "pets"))
    created = _create(client, image_document(dataset_id))
    pid = created["id"]
    assert pid.startswith("dp_") and created["revision"] == 1
    assert next(n for n in created["document"]["nodes"] if n["id"] == "resize")["summary"] == "16 × 16 · ImageNet"
    listed = client.get("/api/v1/data-pipelines").json()
    assert [(p["id"], p["output_dataset_name"]) for p in listed] == [(pid, "pets-clean")]
    assert client.get("/api/v1/pipelines/definitions").json() == []  # the Workspace lists training pipelines only
    assert client.get(f"/api/v1/pipelines/definitions/{pid}").status_code == 404

    body = {"name": "prep2", "document": created["document"], "base_revision": 1}
    saved = client.put(f"/api/v1/data-pipelines/{pid}", json=body)
    assert saved.status_code == 200 and saved.json()["revision"] == 2
    assert client.put(f"/api/v1/data-pipelines/{pid}", json=body).status_code == 409
    assert client.put(f"/api/v1/data-pipelines/{pid}", json={**body, "base_revision": None}).status_code == 400

    yaml_text = client.get(f"/api/v1/data-pipelines/{pid}/yaml").json()
    assert yaml_text["format"] == "yaml" and "name: prep2" in yaml_text["text"]

    assert client.get(f"/api/v1/data-pipelines/{pid}", headers={"X-Project-Id": "other"}).status_code == 404
    assert client.get("/api/v1/data-pipelines", headers={"X-Project-Id": "other"}).json() == []
    assert client.delete(f"/api/v1/data-pipelines/{pid}", headers={"X-Project-Id": "other"}).status_code == 404
    assert client.delete(f"/api/v1/data-pipelines/{pid}").status_code == 204
    assert client.get(f"/api/v1/data-pipelines/{pid}").status_code == 404


def test_a_bad_document_is_a_400_naming_the_step(env: Any) -> None:
    client, _, _ = env
    response = client.post(
        "/api/v1/data-pipelines",
        json={"name": "x", "document": {"nodes": [node("a", "nope")], "edges": []}},
    )
    assert response.status_code == 400 and response.json()["detail"]["node_id"] == "a"


def test_a_preview_has_samples_files_stats_and_is_cached(env: Any, tmp_path: Path) -> None:
    client, datasets, _ = env
    dataset_id = upload_folder(datasets, image_folder(tmp_path / "pets"))
    pid = _create(client, image_document(dataset_id))["id"]
    response = client.post(f"/api/v1/data-pipelines/{pid}/previews", json={"node_id": "aug", "sample_rows": 50})
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["sampled_rows"] == 7
    assert {s["label"] for s in preview["samples"]} == {"original", "augmented"}
    assert preview["node_stats"]["clean"] == {**preview["node_stats"]["clean"], "rows_in": 7, "rows_out": 5}
    assert next(f for f in preview["schema"] if f["name"] == "image")["shape"] == [3, 16, 16]
    counts = next(s for s in preview["stats"] if s["name"] == "label")["counts"]
    assert set(counts) == {"cat", "dog"} and sum(counts.values()) == preview["node_stats"]["aug"]["rows_out"]
    sample = preview["samples"][0]
    files = f"/api/v1/data-pipelines/{pid}/previews/{preview['preview_id']}/files"
    picture = client.get(f"{files}/{sample['after_file']}")
    assert picture.status_code == 200 and picture.headers["content-type"] == "image/png"
    assert client.get(f"{files}/meta.json").status_code == 404
    assert client.get(f"{files}/..%2F..%2Fruns.db").status_code == 404
    assert client.get(f"{files}/{sample['after_file']}", headers={"X-Project-Id": "other"}).status_code == 404

    again = client.post(f"/api/v1/data-pipelines/{pid}/previews", json={"node_id": "aug", "sample_rows": 50}).json()
    assert again["preview_id"] == preview["preview_id"]
    shown = client.get(f"/api/v1/data-pipelines/{pid}").json()
    assert shown["latest_preview"]["preview_id"] == preview["preview_id"] and "aug" in shown["node_stats"]

    document = client.get(f"/api/v1/data-pipelines/{pid}").json()["document"]
    client.put(f"/api/v1/data-pipelines/{pid}", json={"name": "prep", "document": document, "base_revision": 1})
    assert client.get(f"{files}/{sample['after_file']}").status_code == 404  # a new revision drops old previews
    assert client.get(f"/api/v1/data-pipelines/{pid}").json()["latest_preview"] is None


def test_a_preview_reports_a_step_error_as_a_diagnostic(env: Any, tmp_path: Path) -> None:
    client, datasets, _ = env
    dataset_id = upload_folder(datasets, image_folder(tmp_path / "pets"))
    document = {
        "nodes": [node("src", "image_folder", dataset_id=dataset_id), node("f", "filter_rows", column="nope")],
        "edges": edges(("src", "f")),
    }
    pid = _create(client, document)["id"]
    preview = client.post(f"/api/v1/data-pipelines/{pid}/previews", json={"node_id": "f"}).json()
    assert [(d["node_id"], d["severity"], d["field"]) for d in preview["diagnostics"]] == [("f", "error", "column")]
    assert client.post(f"/api/v1/data-pipelines/{pid}/previews", json={"node_id": "zz"}).status_code == 400


def test_a_build_starts_a_job_on_the_saved_revision(env: Any, tmp_path: Path) -> None:
    client, datasets, controller = env
    dataset_id = upload_folder(datasets, image_folder(tmp_path / "pets"))
    pid = _create(client, image_document(dataset_id))["id"]
    response = client.post(f"/api/v1/data-pipelines/{pid}/builds")
    assert response.status_code == 202 and response.json()["execution_id"] == "ex-1"
    config = controller.started[0]
    assert (config.pipeline_id, config.revision, config.project_id) == (pid, 1, "default")
    no_output = _create(client, {"nodes": [node("src", "image_folder", dataset_id=dataset_id)], "edges": []})["id"]
    assert client.post(f"/api/v1/data-pipelines/{no_output}/builds").status_code == 400
    assert client.post(f"/api/v1/data-pipelines/{pid}/builds", headers={"X-Project-Id": "other"}).status_code == 404


def test_input_columns_of_an_unsaved_document(env: Any, tmp_path: Path) -> None:
    client, datasets, _ = env
    dataset_id = upload_folder(datasets, image_folder(tmp_path / "pets"))
    document = image_document(dataset_id)
    target = document["nodes"][1]["id"]
    response = client.post("/api/v1/data-pipelines/columns", json={"document": document, "node_id": target})
    assert response.status_code == 200, response.text
    assert "label" in [c["name"] for c in response.json()["columns"]]
    bad = client.post("/api/v1/data-pipelines/columns", json={"document": document, "node_id": "nope"})
    assert bad.status_code == 400


def test_output_columns_of_a_saved_pipeline(env: Any, tmp_path: Path) -> None:
    client, datasets, _ = env
    dataset_id = upload_folder(datasets, image_folder(tmp_path / "pets"))
    pid = _create(client, image_document(dataset_id))["id"]
    response = client.get(f"/api/v1/data-pipelines/{pid}/output-columns")
    assert response.status_code == 200, response.text
    body = response.json()
    assert "label" in [c["name"] for c in body["columns"]]
    assert client.get("/api/v1/data-pipelines/nope/output-columns").status_code == 404


def test_the_code_of_an_unsaved_document(env: Any, tmp_path: Path) -> None:
    client, datasets, _ = env
    document = image_document(upload_folder(datasets, image_folder(tmp_path / "pets")))
    document["framework"] = "pandas"
    response = client.post("/api/v1/data-pipelines/code", json={"name": "pets", "document": document})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["format"] == "python"
    assert "the data pipeline as a pandas script" in body["text"]
    compile(body["text"], "<pipeline>", "exec")
    document["framework"] = "nope"
    bad = client.post("/api/v1/data-pipelines/code", json={"name": "pets", "document": document})
    assert bad.status_code == 400
    assert bad.json()["detail"]["field"] == "framework"
    assert auth.action_for("POST", "/data-pipelines/code") == "read"  # it computes and stores nothing
