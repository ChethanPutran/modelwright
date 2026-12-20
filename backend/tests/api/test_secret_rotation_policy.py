"""ISS-0320: a rotation policy per secret, settable when adding and editing, shown on the list, and a reminder in the
notifications once the secret is due or overdue."""

from __future__ import annotations

import asyncio
import base64
import os
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update

from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import store as identity
from backend.core.tenancy.secrets.store import SecretRow, get_secret_store, reset_secret_store
from backend.main import app


def _reset() -> None:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    asyncio.run(reset_secret_store())


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    _reset()
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "RUNTIME_PATH", tmp_path)
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    monkeypatch.setattr(settings, "API_TOKENS", "")
    monkeypatch.setattr(settings, "SECRET_ROTATION_DAYS", 0)
    monkeypatch.setattr(settings, "SECRETS_KEY", base64.urlsafe_b64encode(os.urandom(32)).decode())
    with TestClient(app) as test_client:
        yield test_client
    _reset()


def _add(client: TestClient, name: str, **extra: Any) -> dict[str, Any]:
    body = {"name": name, "value": "v-1", "scope": "project", "stages": ["data_collection"], **extra}
    response = client.post("/api/v1/secrets", json=body)
    assert response.status_code == 201, response.text
    return dict(response.json())


def _age(client: TestClient, name: str, days: int) -> None:
    """Make the secret's last rotation ``days`` ago."""

    async def go() -> None:
        store = get_secret_store()
        await store.ready()
        async with store._session() as session, session.begin():
            await session.execute(
                update(SecretRow)
                .where(SecretRow.name == name)
                .values(rotated_at=datetime.now(UTC) - timedelta(days=days))
            )

    asyncio.run(go())


def test_the_policy_is_set_when_adding_changed_and_cleared(client: TestClient) -> None:
    plain = _add(client, "PLAIN")
    assert plain["rotation_policy_days"] is None and plain["rotation_state"] == "no_policy"
    assert plain["own_rotation_policy"] is False

    secret = _add(client, "KAGGLE_KEY", rotation_policy_days=90)
    assert secret["rotation_policy_days"] == 90 and secret["own_rotation_policy"] is True
    assert secret["rotation_state"] == "ok"
    assert {s["name"]: s["rotation_policy_days"] for s in client.get("/api/v1/secrets").json()}["KAGGLE_KEY"] == 90

    edited = client.patch("/api/v1/secrets/KAGGLE_KEY", json={"rotation_policy_days": 30}).json()
    assert edited["rotation_policy_days"] == 30
    untouched = client.patch("/api/v1/secrets/KAGGLE_KEY", json={"stages": ["training"]}).json()
    assert untouched["rotation_policy_days"] == 30  # a PATCH without the field leaves the policy alone
    cleared = client.patch("/api/v1/secrets/KAGGLE_KEY", json={"rotation_policy_days": None}).json()
    assert cleared["rotation_policy_days"] is None and cleared["own_rotation_policy"] is False

    events = client.get("/api/v1/audit/events", params={"resource_type": "secret"}).json()["items"]
    detail = client.get(f"/api/v1/audit/events/{events[0]['id']}").json()
    assert detail["changes"] == {"rotation policy": {"before": "30 days", "after": "project default"}}


def test_the_policy_is_validated_and_the_project_default_applies_without_one(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    for bad in (0, -5, 4000):
        assert (
            client.post(
                "/api/v1/secrets",
                json={
                    "name": "BAD",
                    "value": "x",
                    "scope": "project",
                    "stages": ["training"],
                    "rotation_policy_days": bad,
                },
            ).status_code
            == 422
        )
    _add(client, "DEFAULTED")
    monkeypatch.setattr(settings, "SECRET_ROTATION_DAYS", 20)
    listed = client.get("/api/v1/secrets").json()[0]
    assert listed["rotation_policy_days"] == 20 and listed["own_rotation_policy"] is False


def test_a_secret_due_for_rotation_is_a_notification_until_it_is_rotated(client: TestClient) -> None:
    _add(client, "SOON", rotation_policy_days=30)
    _add(client, "LATE", rotation_policy_days=30)
    _add(client, "FINE", rotation_policy_days=30)
    _age(client, "SOON", 20)
    _age(client, "LATE", 45)

    items = client.get("/api/v1/notifications").json()["items"]
    due = {n["target"]["id"]: n for n in items if n["kind"] == "secret_rotation_due"}
    assert set(due) == {"SOON", "LATE"}
    assert due["LATE"]["severity"] == "error" and "overdue" in due["LATE"]["title"]
    assert due["SOON"]["severity"] == "warning" and due["SOON"]["target"]["kind"] == "secret"
    assert client.get("/api/v1/notifications/counts").json()["alerts_unread"] == 2

    client.patch(f"/api/v1/notifications/{due['LATE']['id']}", json={"read": True})
    assert client.get("/api/v1/notifications/counts").json()["alerts_unread"] == 1

    client.post("/api/v1/secrets/LATE/rotate", json={"value": "v-2"})
    kinds = [
        n["target"]["id"]
        for n in client.get("/api/v1/notifications").json()["items"]
        if n["kind"] == "secret_rotation_due"
    ]
    assert kinds == ["SOON"]


def test_viewers_get_no_rotation_reminders(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _add(client, "LATE", rotation_policy_days=30)
    _age(client, "LATE", 45)
    from backend.core.tenancy.identity.store import Principal

    viewer = Principal(subject="v", name="V", role="viewer", via="token", user_id="u_v")
    from backend.controllers.workspace_controller import WorkspaceController

    found = asyncio.run(WorkspaceController._secret_rotations("default", viewer, {}))
    assert found == []
