"""Bundle import (d21 "Bundle", ISS-0085): upload with signature and hash checks, a preview against the project, and
an apply job that creates graphs, dataset versions and run records with keep / replace / rename."""

from __future__ import annotations

import asyncio
import base64
import copy
import io
import json
import os
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.templates import get_template
from backend.core.features.bundles import imports, service
from backend.core.features.bundles.import_store import reset_import_store
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import store as identity
from backend.dependencies.controller import get_orchestrator
from backend.main import app

RUN_ID = "5b1e0c9a-3f1e-4c55-9a51-0f6c2a1d7e11"
RUN = {
    "execution_id": RUN_ID,
    "pipeline_name": "tiny run",
    "project_id": "default",
    "run_number": 1,
    "status": "completed",
    "started_at": "2026-12-01T10:00:00+00:00",
    "ended_at": "2026-12-01T10:30:00+00:00",
    "steps": [{"node_id": "train", "name": "Train", "type": "model_training", "status": "completed"}],
}


def _package(out_features: int = 1, name: str = "tiny-mlp") -> ModelPackage:
    template = get_template("mlp_regressor")
    assert template is not None
    data: dict[str, Any] = copy.deepcopy(template["package"])
    head = next(n for n in data["definitions"]["Model"]["nodes"] if n["id"] == "head")
    head["params"]["out_features"] = out_features
    data["name"] = name
    return ModelPackage.model_validate(data)


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    asyncio.run(reset_import_store())
    url = f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"
    for name, value in (
        ("RUN_STORE_URL", url),
        ("RUNTIME_PATH", tmp_path),
        ("MODEL_STORAGE_PATH", tmp_path / "models"),
        ("DATA_STORAGE_PATH", tmp_path / "data"),
        ("API_TOKENS", ""),
        ("OIDC_ISSUER", ""),
        ("SECRETS_KEY", base64.urlsafe_b64encode(os.urandom(32)).decode()),
    ):
        monkeypatch.setattr(settings, name, value)

    async def seed() -> None:
        store = RunStore(url)
        await store.start()
        await store.save(RUN)
        await store.close()

    asyncio.run(seed())
    service.graph_store().create(_package(), "default")
    writer = service.dataset_store().writer("reviews.csv")
    writer.write(b"text,label\ngood,1\nbad,0\n")
    writer.finish()
    # The export lists runs through the orchestrator, and the import routes read the same store.
    monkeypatch.setattr(get_orchestrator(), "run_store", RunStore(url))
    yield TestClient(app)
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    asyncio.run(reset_import_store())


def _export(client: TestClient) -> bytes:
    preview = client.get("/api/v1/bundles/export-preview").json()
    dataset_key = next(g for g in preview["groups"] if g["kind"] == "dataset_version")["items"][0]["key"]
    accepted = client.post(
        "/api/v1/bundles/exports",
        json={
            "groups": ["model_graph", "dataset_version", "run_record"],
            "items": [{"key": dataset_key, "included": True, "option": "full"}],
        },
    ).json()
    service.exports.wait(accepted["export_id"])
    return client.get(f"/api/v1/bundles/exports/{accepted['export_id']}/download").content


def _upload(client: TestClient, content: bytes, headers: dict[str, str] | None = None) -> Any:
    files = {"file": ("project.mwbundle", content, "application/octet-stream")}
    return client.post("/api/v1/bundles/imports", files=files, headers=headers or {})


def _project(client: TestClient, name: str) -> dict[str, str]:
    return {"X-Project-Id": client.post("/api/v1/projects", json={"name": name}).json()["id"]}


def _apply(client: TestClient, import_id: str, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    accepted = client.post(f"/api/v1/bundles/imports/{import_id}/apply", json=body, headers=headers)
    assert accepted.status_code == 202, accepted.text
    imports.jobs.wait(accepted.json()["job_id"])
    return accepted.json()


def _job(job_id: str) -> dict[str, Any] | None:
    async def read() -> dict[str, Any] | None:
        store = RunStore(f"sqlite+aiosqlite:///{settings.RUNTIME_PATH / 'runs.db'}")
        try:
            return await store.get_job(job_id)
        finally:
            await store.close()

    return asyncio.run(read())


def _runs(project_id: str) -> list[dict[str, Any]]:
    async def read() -> list[dict[str, Any]]:
        store = RunStore(f"sqlite+aiosqlite:///{settings.RUNTIME_PATH / 'runs.db'}")
        try:
            return await store.list(project_id=project_id)
        finally:
            await store.close()

    return asyncio.run(read())


def test_a_bundle_imports_into_another_project_as_new_items(client: TestClient) -> None:
    bundle = _export(client)
    other = _project(client, "Copy")
    created = _upload(client, bundle, other)
    assert created.status_code == 201, created.text
    preview = created.json()
    assert preview["signature_valid"] and preview["hashes_valid"]
    assert preview["source_project_name"] == "Default"
    statuses = {i["kind"]: i for i in preview["items"]}
    assert statuses["model_graph"]["status"] == "new" and statuses["dataset_version"]["status"] == "new"
    # The run id is taken (by the source project): importing it needs a new id.
    assert statuses["run_record"]["status"] == "name_clash"
    assert statuses["run_record"]["default_resolution"] == "rename"

    accepted = _apply(client, preview["import_id"], {"resolutions": {}}, other)
    job = _job(accepted["job_id"])
    assert job is not None and job["status"] == "completed", job
    assert job["metrics"] == {"imported": 3, "skipped": 0, "failed": 0}
    project_id = other["X-Project-Id"]
    [graph] = service.graph_store().list(project_id)
    assert graph["name"] == "tiny-mlp"
    [dataset] = service.dataset_store().list(project_id)
    assert dataset["name"] == "reviews.csv" and Path(dataset["path"]).read_bytes() == b"text,label\ngood,1\nbad,0\n"
    [run] = _runs(project_id)
    assert run["execution_id"] != RUN_ID and run["pipeline_name"] == "tiny run (imported)" and run["run_number"] == 1
    events = client.get("/api/v1/audit/events", params={"action": "bundle_imported"}).json()["items"]
    assert events and events[0]["resource_id"] == preview["import_id"]


def test_reimporting_into_the_source_project_finds_identical_and_changed_items(client: TestClient) -> None:
    bundle = _export(client)
    graphs = service.graph_store()
    [graph] = graphs.list("default")
    graphs.save(graph["id"], _package(out_features=3))  # the project moved on: the bundled revision is in its history
    preview = _upload(client, bundle).json()
    statuses = {i["kind"]: i["status"] for i in preview["items"]}
    assert statuses == {
        "model_graph": "exists_other_version",
        "dataset_version": "identical",
        "run_record": "identical",
    }

    graph_key = next(i["key"] for i in preview["items"] if i["kind"] == "model_graph")
    accepted = _apply(client, preview["import_id"], {"resolutions": {graph_key: "replace"}}, {})
    job = _job(accepted["job_id"])
    assert job is not None and job["metrics"] == {"imported": 1, "skipped": 2, "failed": 0}
    [graph] = graphs.list("default")
    assert graph["revision_count"] == 3  # the bundled content became the newest revision
    assert len(service.dataset_store().list("default")) == 1


def test_an_unrelated_graph_of_the_same_name_is_a_clash_and_rename_keeps_both(client: TestClient) -> None:
    bundle = _export(client)
    other = _project(client, "Clash")
    service.graph_store().create(_package(out_features=5), other["X-Project-Id"])
    preview = _upload(client, bundle, other).json()
    graph_item = next(i for i in preview["items"] if i["kind"] == "model_graph")
    assert graph_item["status"] == "name_clash" and graph_item["existing_label"] == "tiny-mlp · rev 1"
    _apply(
        client,
        preview["import_id"],
        {"resolutions": {graph_item["key"]: "rename"}, "rename_to": {graph_item["key"]: "tiny-mlp-v2"}},
        other,
    )
    names = sorted(g["name"] for g in service.graph_store().list(other["X-Project-Id"]))
    assert names == ["tiny-mlp", "tiny-mlp-v2"]


def test_a_failing_resolution_is_reported_and_the_other_items_apply(client: TestClient) -> None:
    bundle = _export(client)
    other = _project(client, "Partial")
    preview = _upload(client, bundle, other).json()
    run_key = next(i["key"] for i in preview["items"] if i["kind"] == "run_record")
    accepted = _apply(client, preview["import_id"], {"resolutions": {run_key: "replace"}}, other)
    job = _job(accepted["job_id"])
    assert job is not None and job["status"] == "completed"
    assert job["metrics"] == {"imported": 2, "skipped": 0, "failed": 1}
    assert "another project; choose rename" in job["summary"]


def test_apply_is_once_per_import_and_per_project(client: TestClient) -> None:
    preview = _upload(client, _export(client)).json()
    other = _project(client, "Elsewhere")
    url = f"/api/v1/bundles/imports/{preview['import_id']}/apply"
    assert client.post(url, json={"resolutions": {}}, headers=other).status_code == 404
    assert client.post(url, json={"resolutions": {"model_graph:nope": "keep"}}).status_code == 422
    _apply(client, preview["import_id"], {"resolutions": {}}, {})
    assert client.post(url, json={"resolutions": {}}).status_code == 409
    assert client.post("/api/v1/bundles/imports/bi_000000/apply", json={"resolutions": {}}).status_code == 404


def _rewrite(bundle: bytes, change: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(bundle)) as source, zipfile.ZipFile(out, "w") as target:
        for info in source.infolist():
            target.writestr(info.filename, change.get(info.filename, source.read(info)))
    return out.getvalue()


def test_a_modified_file_fails_the_hash_check_and_cannot_be_applied(client: TestClient) -> None:
    bundle = _export(client)
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        data_file = next(n for n in archive.namelist() if n.endswith("/files/reviews.csv"))
    preview = _upload(client, _rewrite(bundle, {data_file: b"text,label\nevil,1\n"})).json()
    assert preview["signature_valid"] and not preview["hashes_valid"]
    refused = client.post(f"/api/v1/bundles/imports/{preview['import_id']}/apply", json={"resolutions": {}})
    assert refused.status_code == 409 and "hashes" in refused.json()["detail"]


def test_a_bundle_signed_with_another_key_is_flagged(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = _export(client)
    monkeypatch.setattr(settings, "SECRETS_KEY", base64.urlsafe_b64encode(os.urandom(32)).decode())
    preview = _upload(client, bundle).json()
    assert not preview["signature_valid"] and preview["hashes_valid"]
    refused = client.post(f"/api/v1/bundles/imports/{preview['import_id']}/apply", json={"resolutions": {}})
    assert refused.status_code == 409 and "signature" in refused.json()["detail"]


def test_unreadable_and_unsafe_uploads_are_refused_and_not_kept(client: TestClient) -> None:
    assert _upload(client, b"not a zip").status_code == 422
    assert _upload(client, b"").status_code == 422
    traversal = io.BytesIO()
    with zipfile.ZipFile(traversal, "w") as archive:
        archive.writestr("manifest.json", "{}")
        archive.writestr("../escape.txt", "x")
    refused = _upload(client, traversal.getvalue())
    assert refused.status_code == 422 and "unsafe path" in refused.json()["detail"]
    bundle = _export(client)
    manifest = json.loads(zipfile.ZipFile(io.BytesIO(bundle)).read("manifest.json"))
    manifest["items"][0]["files"].append({"path": "items/elsewhere/x.csv", "sha256": "0" * 64})
    bad = _upload(client, _rewrite(bundle, {"manifest.json": json.dumps(manifest).encode()}))
    assert bad.status_code == 422 and "outside its folder" in bad.json()["detail"]
    assert not any((imports.imports_root()).iterdir())


def test_the_paper_a_graph_came_from_survives_export_and_import(client: TestClient) -> None:
    graphs = service.graph_store()
    [graph] = graphs.list("default")
    paper = {"source": "doc-explainer", "doc_id": "d1", "title": "A paper", "role": "variant", "idea": "wider head"}
    source = {"page": 4, "quote": "a hidden size of 64", "stated": True}
    data = _package().model_dump(mode="json")
    data["x-paper"] = paper
    data["definitions"]["Model"]["nodes"][0]["x-source"] = source
    graphs.save(graph["id"], ModelPackage.model_validate(data))
    other = _project(client, "Annotated")
    preview = _upload(client, _export(client), other).json()
    _apply(client, preview["import_id"], {"resolutions": {}}, other)
    [imported] = graphs.list(other["X-Project-Id"])
    package = graphs.get(imported["id"])["package"]
    assert package["x-paper"] == paper
    assert package["definitions"]["Model"]["nodes"][0]["x-source"] == source
