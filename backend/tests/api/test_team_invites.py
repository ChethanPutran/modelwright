"""Team invites (d21 "Team"): admins invite an email with a role; the link creates the user once."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.main import app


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


def _token(invite: dict[str, str]) -> str:
    return parse_qs(urlparse(invite["accept_url"]).fragment)["token"][0]


def test_invite_accept_creates_the_user_with_the_role(admin: tuple[TestClient, dict[str, str]]) -> None:
    client, headers = admin
    created = client.post(
        "/api/v1/auth/invites", json={"email": "Li@Lab.example", "role": "developer"}, headers=headers
    )
    assert created.status_code == 201, created.text
    invite = created.json()
    assert invite["email"] == "li@lab.example" and invite["status"] == "pending" and invite["accept_url"]
    listed = client.get("/api/v1/auth/invites", headers=headers).json()
    assert [i["id"] for i in listed] == [invite["id"]] and listed[0]["accept_url"] is None

    # Duplicate invite, then resend: the old link stops working.
    again = client.post("/api/v1/auth/invites", json={"email": "li@lab.example", "role": "viewer"}, headers=headers)
    assert again.status_code == 409
    resent = client.post(f"/api/v1/auth/invites/{invite['id']}/resend", headers=headers).json()
    old = client.post("/api/v1/auth/invites/accept", json={"token": _token(invite), "name": "Li"})
    assert old.status_code == 400

    accepted = client.post("/api/v1/auth/invites/accept", json={"token": _token(resent), "name": "Li"})
    assert accepted.status_code == 201, accepted.text
    user = accepted.json()["user"]
    assert user["role"] == "developer" and user["email"] == "li@lab.example"
    as_li = {"Authorization": f"Bearer {accepted.json()['token']}"}
    assert client.get("/api/v1/auth/me", headers=as_li).json()["name"] == "Li"
    assert client.post("/api/v1/auth/invites/accept", json={"token": _token(resent), "name": "Li2"}).status_code == 400
    assert client.get("/api/v1/auth/invites", headers=headers).json() == []
    # A user with that email now exists.
    assert (
        client.post(
            "/api/v1/auth/invites", json={"email": "li@lab.example", "role": "viewer"}, headers=headers
        ).status_code
        == 409
    )
    events = client.get("/api/v1/audit/events", params={"action": "invite_sent"}, headers=headers).json()["items"]
    assert [e["outcome"] for e in events] == ["failed", "success", "failed", "success"]  # the 409s are failures


def test_the_link_opens_the_invite_page_on_the_admin_s_address(admin: tuple[TestClient, dict[str, str]]) -> None:
    client, headers = admin
    body = {"email": "li@lab.example", "role": "viewer"}
    invite = client.post(
        "/api/v1/auth/invites", json=body, headers={**headers, "Origin": "https://ml.lab.example"}
    ).json()
    assert invite["accept_url"].startswith("https://ml.lab.example/invite#token=mwi_")  # https behind a proxy too
    resend = f"/api/v1/auth/invites/{invite['id']}/resend"
    for odd in ({}, {"Origin": "null"}):  # a script, or a page without an address
        again = client.post(resend, headers={**headers, **odd}).json()
        assert again["accept_url"].startswith("http://testserver/invite#token=mwi_")


def test_cancel_validation_and_admin_only(admin: tuple[TestClient, dict[str, str]]) -> None:
    client, headers = admin
    assert (
        client.post("/api/v1/auth/invites", json={"email": "nope", "role": "viewer"}, headers=headers).status_code
        == 400
    )
    invite = client.post(
        "/api/v1/auth/invites", json={"email": "a@b.example", "role": "viewer"}, headers=headers
    ).json()
    assert client.delete(f"/api/v1/auth/invites/{invite['id']}", headers=headers).status_code == 204
    assert client.delete(f"/api/v1/auth/invites/{invite['id']}", headers=headers).status_code == 404
    assert client.post(f"/api/v1/auth/invites/{invite['id']}/resend", headers=headers).status_code == 404
    assert client.post("/api/v1/auth/invites/accept", json={"token": _token(invite), "name": "A"}).status_code == 400

    dev = client.post("/api/v1/auth/users", json={"name": "Dev", "role": "developer"}, headers=headers).json()
    token = client.post("/api/v1/auth/tokens", json={"name": "t", "user_id": dev["id"]}, headers=headers).json()
    as_dev = {"Authorization": f"Bearer {token['token']}"}
    assert client.get("/api/v1/auth/invites", headers=as_dev).status_code == 403
    assert (
        client.post("/api/v1/auth/invites", json={"email": "c@d.example", "role": "viewer"}, headers=as_dev).status_code
        == 403
    )
