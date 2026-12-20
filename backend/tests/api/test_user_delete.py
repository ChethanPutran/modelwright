"""ISS-0274: an admin deletes a user (not themselves, not the last admin); memberships and tokens go; it is audited."""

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
def admin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, dict[str, str]]]:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    token = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", auth.hash_token(token))
    yield TestClient(app), {"Authorization": f"Bearer {token}"}
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())


def _user(client: TestClient, headers: dict[str, str], name: str, role: str) -> dict[str, str]:
    return client.post(f"{API}/auth/users", json={"name": name, "role": role}, headers=headers).json()


def test_deleting_a_user_removes_memberships_and_tokens_and_is_audited(
    admin: tuple[TestClient, dict[str, str]],
) -> None:
    client, headers = admin
    person = _user(client, headers, "Leaver", "developer")
    project = client.post(f"{API}/projects", json={"name": "Lab"}, headers=headers).json()["id"]
    assert (
        client.put(
            f"{API}/projects/{project}/members/{person['id']}", json={"role": "developer"}, headers=headers
        ).status_code
        == 200
    )
    made = client.post(f"{API}/auth/tokens", json={"name": "ci", "user_id": person["id"]}, headers=headers)
    assert made.status_code == 201, made.text
    secret = made.json()["token"]
    assert client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {secret}"}).status_code == 200

    gone = client.delete(f"{API}/auth/users/{person['id']}", headers=headers)
    assert gone.status_code == 204, gone.text
    assert person["id"] not in [u["id"] for u in client.get(f"{API}/auth/users", headers=headers).json()]
    assert person["id"] not in [
        m["user_id"] for m in client.get(f"{API}/projects/{project}/members", headers=headers).json()
    ]
    assert client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {secret}"}).status_code == 401
    assert client.delete(f"{API}/auth/users/{person['id']}", headers=headers).status_code == 404

    events = client.get(f"{API}/audit/events", params={"action": "user_deleted"}, headers=headers).json()["items"]
    assert [(e["outcome"], e["resource_label"]) for e in events] == [
        ("failed", person["id"]),  # the second delete: no such user
        ("success", "Leaver"),
    ]


def test_the_last_admin_the_bootstrap_admin_and_yourself_cannot_be_deleted(
    admin: tuple[TestClient, dict[str, str]],
) -> None:
    client, headers = admin
    assert (
        client.post(f"{API}/auth/tokens", json={"name": "mine"}, headers=headers).status_code == 201
    )  # creates the bootstrap admin's user row
    other = _user(client, headers, "Second Admin", "admin")
    boot = next(u for u in client.get(f"{API}/auth/users", headers=headers).json() if u["subject"] == "local:admin")
    token = client.post(f"{API}/auth/tokens", json={"name": "t", "user_id": other["id"]}, headers=headers).json()[
        "token"
    ]
    as_other = {"Authorization": f"Bearer {token}"}

    refused = client.delete(f"{API}/auth/users/{boot['id']}", headers=as_other)  # the bootstrap admin is never deleted
    assert refused.status_code == 400 and "bootstrap" in refused.json()["detail"]
    assert client.delete(f"{API}/auth/users/{other['id']}", headers=as_other).status_code == 400  # yourself

    # With the bootstrap admin disabled, the other admin is the last enabled one.
    assert client.patch(f"{API}/auth/users/{boot['id']}", json={"disabled": True}, headers=as_other).status_code == 200
    last = client.delete(f"{API}/auth/users/{other['id']}", headers=headers)
    assert last.status_code == 400 and "last admin" in last.json()["detail"]
    assert other["id"] in [u["id"] for u in client.get(f"{API}/auth/users", headers=headers).json()]


def test_only_an_admin_deletes_users(admin: tuple[TestClient, dict[str, str]]) -> None:
    client, headers = admin
    dev = _user(client, headers, "Dev", "developer")
    victim = _user(client, headers, "Victim", "viewer")
    token = client.post(f"{API}/auth/tokens", json={"name": "t", "user_id": dev["id"]}, headers=headers).json()["token"]
    assert (
        client.delete(f"{API}/auth/users/{victim['id']}", headers={"Authorization": f"Bearer {token}"}).status_code
        == 403
    )
    assert victim["id"] in [u["id"] for u in client.get(f"{API}/auth/users", headers=headers).json()]
