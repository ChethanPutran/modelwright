"""Federated routes: options, validation, scoping and errors (the runner itself is tested in tests/federated)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.core.features.federated import reset_federated_store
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
