"""Federated routes: options, validation, scoping and errors (the runner itself is tested in test_federated.py), and what is
said and kept without the plugin."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from first_party_plugins import without_plugin_entries

from backend.core.features.federated import get_federated_store, reset_federated_store
from backend.core.features.federated.config import FederatedConfig
from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import store as identity
from backend.main import app


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    asyncio.run(reset_federated_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "API_TOKENS", "")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    yield TestClient(app)
    asyncio.run(reset_federated_store())
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())


def test_options_come_from_the_engine_config(client: TestClient) -> None:
    options = client.get("/api/v1/federated/options").json()
    assert [a["value"] for a in options["aggregation"]] == ["fedavg", "fedprox"]
    assert options["defaults"]["rounds"] == 10 and options["limits"]["rounds"]["max"] == 1000


def test_unknown_job_and_bad_requests(client: TestClient) -> None:
    assert client.get("/api/v1/federated-jobs").json() == []
    assert client.get("/api/v1/federated-jobs/fj_nope").status_code == 404
    assert client.get("/api/v1/federated-jobs/fj_nope/rounds").status_code == 404
    assert client.post("/api/v1/federated-jobs/fj_nope/pause").status_code == 404
    assert client.post("/api/v1/federated-jobs", json={"name": "x", "site_count": 1}).status_code == 422
    assert client.post("/api/v1/federated-jobs", json={"name": "x", "backend": "flower"}).status_code == 400


def test_without_the_plugin_jobs_are_kept_and_the_routes_name_it(client: TestClient) -> None:
    hint = "Federated learning is not available: install or enable the Federated learning plugin on the Plugins screen"
    body = {"name": "new"}
    row = {"project_id": "default", "name": "kept", "status": "completed", "settings": FederatedConfig().model_dump()}
    row |= {"sites": [], "seed": 0, "backend": "builtin", "created_by": None, "created_at": datetime.now(UTC)}
    job_id = asyncio.run(get_federated_store().create(row))["id"]
    with without_plugin_entries("feature"):
        for path in ("federated/options", "federated-jobs", f"federated-jobs/{job_id}"):
            refused = client.get(f"/api/v1/{path}")
            assert refused.status_code == 501 and refused.json()["detail"] == hint
        assert client.post("/api/v1/federated-jobs", json=body).status_code == 501
    assert [j["id"] for j in client.get("/api/v1/federated-jobs").json()] == [job_id]
