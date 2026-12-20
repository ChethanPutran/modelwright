"""Editing one's own profile (PATCH /auth/me): name and email of a token user; refused for the bootstrap admin."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.main import app

API = "/api/v1"


@pytest.fixture
def world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[TestClient, dict[str, str], dict[str, str]]]:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    admin_token = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", auth.hash_token(admin_token))
    client = TestClient(app)
    admin = {"Authorization": f"Bearer {admin_token}"}
    person = client.post(f"{API}/auth/users", json={"name": "Dana", "role": "developer"}, headers=admin).json()
    secret = client.post(f"{API}/auth/tokens", json={"name": "t", "user_id": person["id"]}, headers=admin).json()[
        "token"
    ]
    yield client, admin, {"Authorization": f"Bearer {secret}"}
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())


def test_a_user_edits_their_own_name_and_email(world: tuple[TestClient, dict[str, str], dict[str, str]]) -> None:
    client, admin, dana = world
    done = client.patch(f"{API}/auth/me", json={"name": "  Dana Rao ", "email": "dana@example.com"}, headers=dana)
    assert done.status_code == 200, done.text
    assert done.json()["name"] == "Dana Rao" and done.json()["email"] == "dana@example.com"
    again = client.get(f"{API}/auth/me", headers=dana).json()
    assert (again["name"], again["email"], again["role"]) == ("Dana Rao", "dana@example.com", "developer")
    listed = {u["name"]: u for u in client.get(f"{API}/auth/users", headers=admin).json()}
    assert listed["Dana Rao"]["email"] == "dana@example.com"
    cleared = client.patch(f"{API}/auth/me", json={"email": ""}, headers=dana)
    assert cleared.json()["email"] is None


def test_a_profile_edit_needs_something_to_change_and_a_real_name(
    world: tuple[TestClient, dict[str, str], dict[str, str]],
) -> None:
    client, _, dana = world
    assert client.patch(f"{API}/auth/me", json={}, headers=dana).status_code == 422
    assert client.patch(f"{API}/auth/me", json={"name": ""}, headers=dana).status_code == 422
    assert client.patch(f"{API}/auth/me", json={"name": "   "}, headers=dana).status_code == 400


def test_the_bootstrap_admin_has_no_profile_to_edit(world: tuple[TestClient, dict[str, str], dict[str, str]]) -> None:
    client, admin, _ = world
    refused = client.patch(f"{API}/auth/me", json={"name": "Boss"}, headers=admin)
    assert refused.status_code == 400
    assert "Sign in as a user" in refused.json()["detail"]
