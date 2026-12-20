"""Bundle export (d21 "Bundle"): preview of a project's items, a signed archive with hashes, per-project access."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import io
import json
import os
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.core.features.bundles import service
from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import store as identity
from backend.main import app


def _graph(root: Path, graph_id: str, project_id: str) -> None:
    folder = root / "graphs" / graph_id
    folder.mkdir(parents=True)
    meta = {
        "id": graph_id,
        "name": "tiny-mlp",
        "project_id": project_id,
        "created_at": "2026-12-18T10:00:00Z",
        "updated_at": "2026-12-18T10:00:00Z",
        "revision": "sha256:abcdef0123456789",
        "revisions": [{"hash": "sha256:abcdef0123456789"}],
    }
    (folder / "meta.json").write_text(json.dumps(meta))
    (folder / "working.json").write_text(json.dumps({"id": graph_id, "name": "tiny-mlp", "nodes": []}))


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    for name, value in (
        ("RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"),
        ("RUNTIME_PATH", tmp_path),
        ("MODEL_STORAGE_PATH", tmp_path / "models"),
        ("DATA_STORAGE_PATH", tmp_path / "data"),
        ("API_TOKENS", ""),
        ("OIDC_ISSUER", ""),
        ("SECRETS_KEY", base64.urlsafe_b64encode(os.urandom(32)).decode()),
    ):
        monkeypatch.setattr(settings, name, value)
    _graph(tmp_path / "models", "mg_0123456789ab", "default")
    _graph(tmp_path / "models", "mg_ba9876543210", "p_other0000000")
    writer = service.dataset_store().writer("reviews.csv")
    writer.write(b"text,label\ngood,1\nbad,0\n")
    writer.finish()
    yield TestClient(app)
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())


def test_preview_lists_the_projects_items_with_dataset_options(client: TestClient) -> None:
    preview = client.get("/api/v1/bundles/export-preview").json()
    groups = {g["kind"]: g for g in preview["groups"]}
    assert set(groups) == {"model_graph", "dataset_version", "run_record", "comments"}
    assert [i["id"] for i in groups["model_graph"]["items"]] == ["mg_0123456789ab"]  # not the other project's
    dataset = groups["dataset_version"]["items"][0]
    assert dataset["label"] == "reviews.csv@v1" and dataset["option"] == "metadata_only"
    assert {o["id"] for o in dataset["options"]} == {"full", "metadata_only"}
    assert groups["run_record"]["count"] == 0
    assert preview["file_name"] == "default.mwbundle"
    assert "Secrets are never included" in preview["excluded"]
    assert preview["total_size_bytes"] == sum(g["size_bytes"] for g in preview["groups"])


def test_export_builds_a_signed_bundle_with_hashes(client: TestClient) -> None:
    preview = client.get("/api/v1/bundles/export-preview").json()
    dataset_key = next(g for g in preview["groups"] if g["kind"] == "dataset_version")["items"][0]["key"]
    accepted = client.post(
        "/api/v1/bundles/exports",
        json={
            "file_name": "my export",
            "groups": ["model_graph", "dataset_version"],
            "items": [{"key": dataset_key, "included": True, "option": "full"}],
        },
    )
    assert accepted.status_code == 202, accepted.text
    export_id = accepted.json()["export_id"]
    service.exports.wait(export_id)
    record = client.get(f"/api/v1/bundles/exports/{export_id}").json()
    assert record["status"] == "ready" and record["file_name"] == "my-export.mwbundle"
    assert record["created_by"]["name"] == "Local user"

    download = client.get(f"/api/v1/bundles/exports/{export_id}/download")
    assert download.status_code == 200
    assert hashlib.sha256(download.content).hexdigest() == record["sha256"] == record["sha256"]
    assert len(download.content) == record["size_bytes"]
    with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
        manifest = archive.read("manifest.json")
        signature = json.loads(archive.read("signature.json"))
        expected = hmac.new(service.signing_key(), manifest, hashlib.sha256).hexdigest()
        assert signature["signature"] == expected
        items = json.loads(manifest)["items"]
        assert sorted(i["kind"] for i in items) == ["dataset_version", "model_graph"]
        for item in items:
            for entry in item["files"]:
                assert hashlib.sha256(archive.read(entry["path"])).hexdigest() == entry["sha256"]
        dataset_files = next(i for i in items if i["kind"] == "dataset_version")["files"]
        assert any(f["path"].endswith("/files/reviews.csv") for f in dataset_files)
    events = client.get("/api/v1/audit/events", params={"action": "bundle_exported"}).json()["items"]
    assert events[0]["resource_id"] == export_id and events[0]["outcome"] == "success"


def test_exports_are_per_project_and_choices_are_checked(client: TestClient) -> None:
    accepted = client.post("/api/v1/bundles/exports", json={"groups": ["model_graph"], "items": []}).json()
    service.exports.wait(accepted["export_id"])
    project = client.post("/api/v1/projects", json={"name": "Other"}).json()
    other = {"X-Project-Id": project["id"]}
    assert client.get(f"/api/v1/bundles/exports/{accepted['export_id']}", headers=other).status_code == 404
    assert client.get(f"/api/v1/bundles/exports/{accepted['export_id']}/download", headers=other).status_code == 404
    assert client.get("/api/v1/bundles/exports/bx_000000").status_code == 404
    assert client.get("/api/v1/bundles/exports/../etc").status_code == 404
    bad = client.post(
        "/api/v1/bundles/exports", json={"groups": [], "items": [{"key": "model_graph:nope", "included": True}]}
    )
    assert bad.status_code == 422
