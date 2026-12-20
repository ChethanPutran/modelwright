"""ISS-0231, ISS-0272: GET /auth/capabilities tells the UI what the caller may do in the open project."""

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
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    monkeypatch.setattr(settings, "API_TOKENS", "")
    yield TestClient(app)
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())


def _token_for(client: TestClient, admin: dict[str, str], role: str) -> dict[str, str]:
    user = client.post(f"{API}/auth/users", json={"name": f"{role} person", "role": role}, headers=admin).json()
    made = client.post(f"{API}/auth/tokens", json={"name": "t", "user_id": user["id"]}, headers=admin)
    return {"Authorization": f"Bearer {made.json()['token']}"}


def test_everything_is_allowed_when_authentication_is_off(client: TestClient) -> None:
    body = client.get(f"{API}/auth/capabilities").json()
    assert body["auth_enabled"] is False
    assert all(body["allowed"].values())


def test_allowed_actions_follow_the_role_table_per_role(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    secret = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", auth.hash_token(secret))
    admin = {"Authorization": f"Bearer {secret}"}
    expected = {
        "viewer": {"read": True, "write": False, "run": False, "deploy": False, "admin": False},
        "developer": {"read": True, "write": True, "run": True, "deploy": False, "admin": False},
        "maintainer": {"read": True, "write": True, "run": True, "deploy": True, "admin": False},
        "admin": {"read": True, "write": True, "run": True, "deploy": True, "admin": True},
    }
    for role, allowed in expected.items():
        headers = _token_for(client, admin, role)
        body = client.get(f"{API}/auth/capabilities", headers=headers).json()
        assert body["allowed"] == allowed, role
        assert body["project_role"] == role
        assert body["platform_allowed"] == allowed  # the default project: the platform role is the project role
        assert body["required_role"]["write"] == "developer"
        # the server agrees: what is reported as refused really is (a write route answers 403)
        refused = client.post(f"{API}/secrets", json={}, headers=headers).status_code == 403
        assert refused is (not allowed["deploy"]), role


def test_project_role_is_the_membership_not_the_platform_role(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", auth.hash_token(secret))
    admin = {"Authorization": f"Bearer {secret}"}
    user = client.post(f"{API}/auth/users", json={"name": "Dev", "role": "developer"}, headers=admin).json()
    headers = _token_for_user(client, admin, user["id"])
    project = client.post(f"{API}/projects", json={"name": "Lab"}, headers=admin).json()["id"]
    outside = client.get(f"{API}/auth/capabilities", headers={**headers, "X-Project-Id": project}).json()
    assert outside["project_role"] is None
    assert not any(outside["allowed"].values())
    client.put(f"{API}/projects/{project}/members/{user['id']}", json={"role": "viewer"}, headers=admin)
    inside = client.get(f"{API}/auth/capabilities", headers={**headers, "X-Project-Id": project}).json()
    assert inside["platform_role"] == "developer"
    assert inside["project_role"] == "viewer"
    assert inside["allowed"]["write"] is False
    assert inside["platform_allowed"]["write"] is True  # /auth and /compute check the platform role


def _token_for_user(client: TestClient, admin: dict[str, str], user_id: str) -> dict[str, str]:
    made = client.post(f"{API}/auth/tokens", json={"name": "t", "user_id": user_id}, headers=admin)
    return {"Authorization": f"Bearer {made.json()['token']}"}
