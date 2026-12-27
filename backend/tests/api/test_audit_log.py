"""Audit log (d21 "AuditLog"): writes are recorded by the auth middleware and listed, filtered, detailed and exported."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.core.platform.config import settings
from backend.core.tenancy.audit import events
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.main import app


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


def test_writes_are_recorded_with_details_and_listed_newest_first(client: TestClient) -> None:
    dana = client.post("/api/v1/auth/users", json={"name": "Dana", "role": "viewer"}).json()
    client.patch(f"/api/v1/auth/users/{dana['id']}", json={"role": "developer"})
    client.patch(f"/api/v1/auth/users/{dana['id']}", json={"disabled": True})

    page = client.get("/api/v1/audit/events").json()
    assert [e["action"] for e in page["items"]] == ["user_disabled", "role_changed", "user_created"]
    assert page["total"] == 3 and page["next_cursor"] is None
    changed = page["items"][1]
    assert changed["resource_id"] == dana["id"] and changed["resource_label"] == "Dana"
    assert changed["summary"] == "Dana: viewer → developer"
    assert changed["outcome"] == "success" and changed["client"] == "api" and changed["project_id"] is None
    assert changed["actor"]["name"] == "Local user"

    detail = client.get(f"/api/v1/audit/events/{changed['id']}").json()
    assert detail["changes"] == {"role": {"before": "viewer", "after": "developer"}}
    assert detail["request_id"].startswith("req_")
    assert client.get("/api/v1/audit/events/ae_999999").status_code == 404
    assert client.get("/api/v1/audit/events/nonsense").status_code == 404


def test_reads_and_unaudited_writes_are_not_recorded(client: TestClient) -> None:
    client.get("/api/v1/auth/users")
    client.post("/api/v1/model-studio/validate", json={})
    assert client.get("/api/v1/audit/events").json()["total"] == 0


def test_filters_paging_and_csv_export(client: TestClient) -> None:
    for name in ("Ann", "Ben", "Cat"):
        client.post("/api/v1/auth/users", json={"name": name}, headers={"User-Agent": "Mozilla/5.0"})
    project = client.post("/api/v1/projects", json={"name": "Vision"}).json()
    ann = next(u for u in client.get("/api/v1/auth/users").json() if u["name"] == "Ann")
    client.put(f"/api/v1/projects/{project['id']}/members/{ann['id']}", json={"role": "developer"})

    first = client.get("/api/v1/audit/events", params={"limit": 2}).json()
    assert first["total"] == 5 and len(first["items"]) == 2 and first["next_cursor"]
    rest = client.get("/api/v1/audit/events", params={"limit": 10, "cursor": first["next_cursor"]}).json()
    assert len(rest["items"]) == 3 and rest["next_cursor"] is None
    assert client.get("/api/v1/audit/events", params={"cursor": "!!"}).status_code == 422
    for wrong in ({"action": "bogus"}, {"resource_type": "bogus"}):  # ISS-0276: not an empty page
        assert client.get("/api/v1/audit/events", params=wrong).status_code == 422

    in_project = client.get("/api/v1/audit/events", params={"project_id": project["id"]}).json()
    assert [e["action"] for e in in_project["items"]] == ["member_added"]
    assert in_project["items"][0]["summary"] == "Ann · developer"
    users = client.get("/api/v1/audit/events", params={"resource_type": "user"}).json()
    assert users["total"] == 4 and all(e["client"] == "web" for e in users["items"][1:])
    created = client.get("/api/v1/audit/events", params={"action": "project_created"}).json()["items"]
    assert created[0]["resource_id"] == project["id"] and created[0]["resource_label"] == "Vision"

    export = client.get("/api/v1/audit/events/export", params={"resource_type": "user"})
    assert export.status_code == 200 and export.headers["content-type"].startswith("text/csv")
    assert "attachment" in export.headers["content-disposition"]
    lines = export.text.strip().splitlines()
    assert lines[0].startswith("at,actor,action") and len(lines) == 5


def test_facets_offer_the_recorded_actions_and_retention(client: TestClient) -> None:
    facets = client.get("/api/v1/audit/facets").json()
    assert {a["id"] for a in facets["actions"]} == set(events.ACTION_LABELS)
    assert {"id": "secret", "label": "Secrets"} in facets["resource_types"]
    assert facets["retention_days"] == settings.AUDIT_RETENTION_DAYS


def test_denied_writes_are_recorded_and_only_admins_read_the_log(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    admin_token = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", auth.hash_token(admin_token))
    admin = {"Authorization": f"Bearer {admin_token}"}
    dev = client.post("/api/v1/auth/users", json={"name": "Dev", "role": "developer"}, headers=admin).json()
    token = client.post("/api/v1/auth/tokens", json={"name": "laptop", "user_id": dev["id"]}, headers=admin).json()
    as_dev = {"Authorization": f"Bearer {token['token']}"}

    assert client.get("/api/v1/audit/events", headers=as_dev).status_code == 403
    assert client.get("/api/v1/audit/facets", headers=as_dev).status_code == 403
    assert client.post("/api/v1/auth/users", json={"name": "Eve"}, headers=as_dev).status_code == 403
    assert client.post("/api/v1/secrets", json={}, headers=as_dev).status_code == 403  # maintainers and above

    items = client.get("/api/v1/audit/events", headers=admin).json()["items"]
    assert [(e["action"], e["outcome"], e["actor"]["name"]) for e in items[:2]] == [
        ("secret_created", "denied", "Dev"),
        ("user_created", "denied", "Dev"),
    ]
    assert items[2]["action"] == "token_created" and items[2]["summary"] == "laptop · developer"
    assert items[2]["actor"]["name"] == "admin"


def test_audit_rules_and_client_labels() -> None:
    matched = events.match("DELETE", "/projects/p_0123456789ab/members/u1")
    assert matched and matched.rule.action == "member_removed" and matched.project_id == "p_0123456789ab"
    stopped = events.match("POST", "/pipelines/executions/abc/stop")
    assert stopped and stopped.rule.action == "run_stopped" and stopped.resource_id == "abc"
    assert events.match("POST", "/pipelines/executions/abc/pause") is None
    assert events.match("GET", "/auth/users") is None
    assert events.client_label("modelwright-sdk/0.4.1 python/3.12") == "SDK 0.4.1"
    assert events.client_label("mw/0.4.1") == "CLI 0.4.1"
    assert events.client_label("curl/8.0") == "api"
