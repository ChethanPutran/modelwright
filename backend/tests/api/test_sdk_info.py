"""API & SDK screen (d21 "ApiSdk"): connection details and HTTP snippets for the request's project."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import store as identity
from backend.main import app


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "API_TOKENS", "")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    yield TestClient(app)
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())


def test_sdk_info_describes_the_real_api_for_the_project(client: TestClient) -> None:
    project = client.post("/api/v1/projects", json={"name": "Vision"}).json()
    info = client.get("/api/v1/sdk", headers={"X-Project-Id": project["id"]}).json()
    assert info["project_id"] == project["id"] and info["project_name"] == "Vision"
    assert info["base_url"] == "http://testserver/api/v1"
    assert info["openapi_url"] == "http://testserver/openapi.json"
    assert info["token_env_var"] == "MW_TOKEN"
    assert [c["id"] for c in info["clients"]] == ["python", "cli", "rest"]
    assert {c["package"] for c in info["clients"][:2]} == {"modelwright-sdk"}
    assert f'project_id="{project["id"]}"' in info["clients"][0]["snippets"][0]["code"]
    assert "mw run my-pipeline" in info["clients"][1]["snippets"][0]["code"]
    codes = "\n".join(s["code"] for s in info["clients"][2]["snippets"])
    assert f"X-Project-Id: {project['id']}" in codes and "/pipelines/executions/<execution_id>" in codes
    assert client.get("/api/v1/openapi.json").status_code in (401, 404)  # served at the root, not under the prefix
    assert client.get("/openapi.json").status_code == 200


def test_sdk_info_follows_a_reverse_proxy(client: TestClient) -> None:
    info = client.get(
        "/api/v1/sdk", headers={"X-Forwarded-Proto": "https", "X-Forwarded-Host": "ml.example.org"}
    ).json()
    assert info["base_url"] == "https://ml.example.org/api/v1" and info["project_name"] == "Default"
