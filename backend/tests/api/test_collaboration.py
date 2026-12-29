"""Comments, notes, mentions and the notifications they cause (ISS-0277, ISS-0230), with authentication on and a
project of real members, against real stores in a temporary runtime folder."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.routes import audit as audit_routes
from backend.api.routes import auth as auth_routes
from backend.api.routes import collaboration as collab_routes
from backend.api.routes import projects as project_routes
from backend.api.routes import workspace as workspace_routes
from backend.core.features.collaboration import mentions
from backend.core.features.collaboration.store import reset_collaboration_store
from backend.core.features.monitoring.store import get_monitoring_store, reset_monitoring_store
from backend.core.features.rollouts.store import reset_rollout_store
from backend.core.features.workspace import notifications as run_notifications
from backend.core.features.workspace.store import reset_workspace_store
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.dependencies import controller as controller_deps


class FakeOrchestrator:
    run_store: RunStore

    async def list_executions_with_history(
        self, limit: int = 20, project_id: str | None = None
    ) -> list[dict[str, Any]]:
        return await self.run_store.list(limit, project_id=project_id)

    async def execution_project(self, execution_id: Any) -> str | None:
        stored = await self.run_store.get(str(execution_id))
        return str(stored["project_id"]) if stored else None


ORCHESTRATOR = FakeOrchestrator()


def _h(token: str, project: str | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {token}"}
    if project:
        headers["X-Project-Id"] = project
    return headers


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    for reset in (
        identity.reset_identity_store,
        reset_workspace_store,
        reset_collaboration_store,
        reset_monitoring_store,
        reset_rollout_store,
        reset_audit_store,
    ):
        asyncio.run(reset())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    admin = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", auth.hash_token(admin))
    monkeypatch.setattr(controller_deps, "get_orchestrator", lambda: ORCHESTRATOR)
    store = RunStore(settings.RUN_STORE_URL)
    asyncio.run(store.start())
    ORCHESTRATOR.run_store = store
    app = FastAPI()
    app.add_middleware(auth.TokenAuthMiddleware, prefix="/api/v1")
    for router in (
        auth_routes.router,
        audit_routes.router,
        project_routes.router,
        workspace_routes.router,
        collab_routes.router,
    ):
        app.include_router(router, prefix="/api/v1")
    with TestClient(app) as client:
        people: dict[str, tuple[str, str]] = {}
        for name, role in (("dana", "developer"), ("ravi", "developer"), ("vic", "viewer"), ("zed", "developer")):
            user = client.post(
                "/api/v1/auth/users",
                json={"name": name, "role": role, "email": f"{name}@example.com"},
                headers=_h(admin),
            ).json()
            token = client.post("/api/v1/auth/tokens", json={"name": "t", "user_id": user["id"]}, headers=_h(admin))
            people[name] = (user["id"], token.json()["token"])
        project = client.post("/api/v1/projects", json={"name": "Vision"}, headers=_h(people["dana"][1])).json()
        for name, role in (("ravi", "developer"), ("vic", "viewer")):  # zed stays outside the project
            client.put(
                f"/api/v1/projects/{project['id']}/members/{people[name][0]}", json={"role": role}, headers=_h(admin)
            )
        yield {"client": client, "admin": admin, "people": people, "pid": project["id"], "store": store}
    asyncio.run(store.close())
    for reset in (
        identity.reset_identity_store,
        reset_workspace_store,
        reset_collaboration_store,
        reset_monitoring_store,
        reset_rollout_store,
        reset_audit_store,
    ):
        asyncio.run(reset())


def _as(world: dict[str, Any], name: str) -> dict[str, str]:
    return _h(world["people"][name][1], world["pid"])


def _comment(world: dict[str, Any], who: str, text: str, parent: str | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"text": text}
    if parent:
        body["parent_id"] = parent
    else:
        body["target"] = {"kind": "project", "id": world["pid"]}
    response = world["client"].post("/api/v1/comments", json=body, headers=_as(world, who))
    assert response.status_code == 201, response.text
    return dict(response.json())


def _notes_of(world: dict[str, Any], who: str, filter_name: str = "all") -> list[dict[str, Any]]:
    response = world["client"].get("/api/v1/notifications", params={"filter": filter_name}, headers=_as(world, who))
    assert response.status_code == 200, response.text
    return list(response.json()["items"])


def test_mention_resolution_matches_members_only() -> None:
    members = [
        {"user_id": "u1", "name": "Asha K", "email": "asha@example.com"},
        {"user_id": "u2", "name": "Ravi Rao", "email": "rr@example.com"},
    ]
    found = mentions.resolve("@asha and @RR and @Ravi, @nobody, mail@asha.test", members)
    assert [m["user_id"] for m in found] == ["u1", "u2"]


def test_mention_notifies_a_member_and_not_an_outsider_and_fills_the_mentions_tab(world: dict[str, Any]) -> None:
    created = _comment(world, "dana", "@ravi please look, cc @zed and @ghost")
    assert [m["name"] for m in created["mentions"]] == ["ravi"]  # zed is not a member of the project
    mentions_tab = _notes_of(world, "ravi", "mentions")
    assert [(n["kind"], n["category"], n["actor"]["name"]) for n in mentions_tab] == [("mention", "mention", "dana")]
    assert mentions_tab[0]["target"]["kind"] == "project"
    counts = world["client"].get("/api/v1/notifications/counts", headers=_as(world, "ravi")).json()
    assert counts["mentions_unread"] == 1
    assert _notes_of(world, "dana", "mentions") == []  # not for the author
    assert world["client"].get("/api/v1/notifications", headers=_h(world["people"]["zed"][1])).json()["items"] == []
    # read state works on stored notifications
    nid = mentions_tab[0]["id"]
    patched = world["client"].patch(f"/api/v1/notifications/{nid}", json={"read": True}, headers=_as(world, "ravi"))
    assert patched.status_code == 200 and patched.json()["read"] is True
    assert (
        world["client"].get("/api/v1/notifications/counts", headers=_as(world, "ravi")).json()["mentions_unread"] == 0
    )


def test_a_mention_added_by_an_edit_notifies_once(world: dict[str, Any]) -> None:
    made = _comment(world, "dana", "please check")
    url, dana = f"/api/v1/comments/{made['id']}", _as(world, "dana")
    for text in ("please check @ravi", "please check @ravi today", "please check @ravi and @dana today"):
        assert world["client"].patch(url, json={"text": text}, headers=dana).status_code == 200
    assert [n["text"] for n in _notes_of(world, "ravi", "mentions")] == ["please check @ravi"]
    assert _notes_of(world, "dana", "mentions") == []


def test_reply_notifies_the_author_and_edit_delete_are_author_or_admin_only(world: dict[str, Any]) -> None:
    client = world["client"]
    top = _comment(world, "ravi", "Why did loss spike?")
    reply = _comment(world, "dana", "Learning rate, fixing it", parent=top["id"])
    assert reply["parent_id"] == top["id"] and reply["target"]["kind"] == "project"
    assert [n["kind"] for n in _notes_of(world, "ravi")] == ["comment_reply", "added_to_project"]

    url = f"/api/v1/comments/{top['id']}"
    assert client.patch(url, json={"text": "hijack"}, headers=_as(world, "dana")).status_code == 200  # project admin
    assert client.patch(url, json={"text": "mine"}, headers=_as(world, "ravi")).json()["edited_at"] is not None
    assert client.patch(url, json={"text": "x"}, headers=_as(world, "vic")).status_code == 403  # viewer cannot write
    reply_url = f"/api/v1/comments/{reply['id']}"
    assert client.patch(reply_url, json={"text": "x"}, headers=_as(world, "ravi")).status_code == 403  # not the author
    assert client.delete(reply_url, headers=_as(world, "ravi")).status_code == 403
    assert client.patch(url, json={"resolved": True}, headers=_as(world, "dana")).json()["resolved"] is True
    assert client.patch(reply_url, json={"resolved": True}, headers=_as(world, "dana")).status_code == 422
    assert client.patch(url, json={}, headers=_as(world, "dana")).status_code == 422

    # Deleting the top comment keeps the reply under a placeholder; deleting the reply then hides the thread.
    assert client.delete(url, headers=_as(world, "ravi")).status_code == 204
    listed = client.get("/api/v1/comments", headers=_as(world, "vic")).json()["items"]
    assert [(c["id"], c["deleted"], c["text"]) for c in listed] == [
        (top["id"], True, ""),
        (reply["id"], False, reply["text"]),
    ]
    assert client.patch(url, json={"text": "back"}, headers=_as(world, "ravi")).status_code == 404
    assert client.delete(reply_url, headers=_as(world, "dana")).status_code == 204
    assert client.get("/api/v1/comments", headers=_as(world, "vic")).json()["items"] == []


def test_comments_are_project_scoped_and_validate_targets(world: dict[str, Any]) -> None:
    client = world["client"]
    created = _comment(world, "dana", "hello")
    admin = _h(world["admin"], "default")
    assert client.get("/api/v1/comments", headers=admin).json()["items"] == []
    assert client.patch(f"/api/v1/comments/{created['id']}", json={"text": "x"}, headers=admin).status_code == 404
    assert client.delete(f"/api/v1/comments/{created['id']}", headers=admin).status_code == 404
    gone = {"target": {"kind": "run", "id": "nope"}, "text": "x"}
    assert client.post("/api/v1/comments", json=gone, headers=_as(world, "dana")).status_code == 404
    assert client.post("/api/v1/comments", json={"text": "x"}, headers=_as(world, "dana")).status_code == 422
    assert (
        client.post(
            "/api/v1/comments",
            json={"target": {"kind": "project", "id": "other"}, "text": "x"},
            headers=_as(world, "dana"),
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/v1/comments",
            json={"target": {"kind": "project", "id": world["pid"]}, "text": "  "},
            headers=_as(world, "dana"),
        ).status_code
        == 422
    )
    # A viewer cannot comment; an outsider cannot read.
    body = {"target": {"kind": "project", "id": world["pid"]}, "text": "x"}
    assert client.post("/api/v1/comments", json=body, headers=_as(world, "vic")).status_code == 403
    assert client.get("/api/v1/comments", headers=_h(world["people"]["zed"][1], world["pid"])).status_code == 403
    filtered = client.get("/api/v1/comments", params={"status": "resolved"}, headers=_as(world, "dana")).json()
    assert filtered["items"] == []


def test_comments_on_runs_and_the_activity_feed(world: dict[str, Any]) -> None:
    pid = world["pid"]
    started = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    run = {
        "execution_id": "00000000-0000-0000-0000-000000000001",
        "pipeline_name": "retina",
        "project_id": pid,
        "run_number": 1,
        "status": "completed",
        "started_at": started.isoformat(),
        "ended_at": (started + timedelta(minutes=5)).isoformat(),
        "steps": [],
    }
    asyncio.run(world["store"].save(run))
    client = world["client"]
    body = {"target": {"kind": "run", "id": run["execution_id"]}, "text": "@ravi nice run"}
    made = client.post("/api/v1/comments", json=body, headers=_as(world, "dana"))
    assert made.status_code == 201 and made.json()["target"]["label"] == "#1"
    params = {"target_kind": "run", "target_id": run["execution_id"], "status": "open"}
    assert len(client.get("/api/v1/comments", params=params, headers=_as(world, "vic")).json()["items"]) == 1
    events = client.get("/api/v1/activity", headers=_as(world, "vic")).json()["items"]
    assert any(e["verb"] == "comment_added" and "#1" in e["text"] for e in events)
    assert _notes_of(world, "ravi", "mentions")[0]["target"] == {
        "kind": "run",
        "id": run["execution_id"],
        "label": "#1",
    }


def test_project_notes_save_with_patch_and_notes_use_revisions(world: dict[str, Any]) -> None:
    client, pid = world["client"], world["pid"]
    assert client.get(f"/api/v1/projects/{pid}", headers=_as(world, "ravi")).json()["notes"] is None
    saved = client.patch(f"/api/v1/projects/{pid}", json={"notes": "## Goal\nkappa 0.85"}, headers=_as(world, "ravi"))
    assert saved.status_code == 200 and saved.json()["notes"] == "## Goal\nkappa 0.85"
    assert client.get(f"/api/v1/projects/{pid}", headers=_as(world, "vic")).json()["notes"] == "## Goal\nkappa 0.85"
    assert client.patch(f"/api/v1/projects/{pid}", json={"notes": "x"}, headers=_as(world, "vic")).status_code == 403
    assert (
        client.patch(f"/api/v1/projects/{pid}", json={"name": "Renamed"}, headers=_as(world, "ravi")).status_code == 403
    )
    assert (
        client.patch(f"/api/v1/projects/{pid}", json={"name": "Renamed"}, headers=_as(world, "dana")).status_code == 200
    )

    url = f"/api/v1/notes/project/{pid}"
    note = client.get(url, headers=_as(world, "vic")).json()
    assert note["revision"] == 1 and note["updated_by"]["name"] == "ravi"
    ok = client.put(url, json={"markdown": "v2", "base_revision": 1}, headers=_as(world, "dana"))
    assert ok.status_code == 200 and ok.json()["revision"] == 2
    stale = client.put(url, json={"markdown": "v3", "base_revision": 1}, headers=_as(world, "ravi"))
    assert stale.status_code == 409
    assert client.get(url, headers=_as(world, "vic")).json()["markdown"] == "v2"
    assert client.put(url, json={"markdown": "x"}, headers=_as(world, "vic")).status_code == 403
    assert client.get("/api/v1/notes/run/missing", headers=_as(world, "dana")).status_code == 404


def test_member_added_and_audit_trail(world: dict[str, Any]) -> None:
    client, pid = world["client"], world["pid"]
    client.put(
        f"/api/v1/projects/{pid}/members/{world['people']['zed'][0]}",
        json={"role": "developer"},
        headers=_as(world, "dana"),
    )
    added = _notes_of(world, "zed")
    assert [n["kind"] for n in added] == ["added_to_project"] and added[0]["target"]["kind"] == "project"
    _comment(world, "dana", "audited")
    client.patch(f"/api/v1/projects/{pid}", json={"notes": "n"}, headers=_as(world, "dana"))
    events = client.get("/api/v1/audit/events", params={"limit": 50}, headers=_h(world["admin"], pid)).json()["items"]
    assert {"comment_added", "note_saved", "member_added"} <= {e["action"] for e in events}


def test_stopped_runs_and_deployment_alerts_notify(world: dict[str, Any]) -> None:
    pid = world["pid"]
    started = datetime(2026, 12, 2, 9, 0, tzinfo=UTC)
    for number, status in ((1, "cancelled"), (2, "interrupted"), (3, "completed")):
        asyncio.run(
            world["store"].save(
                {
                    "execution_id": f"00000000-0000-0000-0000-00000000000{number}",
                    "pipeline_name": "retina",
                    "project_id": pid,
                    "run_number": number,
                    "status": status,
                    "started_at": started.isoformat(),
                    "ended_at": None if status == "interrupted" else (started + timedelta(minutes=3)).isoformat(),
                    "steps": [],
                }
            )
        )
    asyncio.run(get_monitoring_store().add_alert(pid, "dep1", None, "critical", "p95 latency above 500 ms", started))
    kinds = {n["kind"] for n in _notes_of(world, "vic")}
    assert {"run_stopped", "run_interrupted", "run_finished", "deployment_alert"} <= kinds
    alerts = _notes_of(world, "vic", "alerts")
    assert {n["kind"] for n in alerts} == {"run_stopped", "run_interrupted", "deployment_alert"}
    assert run_notifications.counts(alerts)["alerts_unread"] == 3


def test_mentionable_lists_the_members_and_every_handle_notifies_that_person(world: dict[str, Any]) -> None:
    response = world["client"].get("/api/v1/comments/mentionable", headers=_as(world, "dana"))
    assert response.status_code == 200, response.text
    listed = response.json()
    names = [m["name"] for m in listed]
    assert names == sorted(names)
    assert "zed" not in names  # not a member of the project
    assert {"dana", "ravi", "vic"} <= set(names)
    ravi = next(m for m in listed if m["name"] == "ravi")
    assert ravi["handle"] == "ravi" and ravi["user_id"] == world["people"]["ravi"][0]
    _comment(world, "dana", f"@{ravi['handle']} please look at this")
    mentions_tab = _notes_of(world, "ravi", "mentions")
    assert len(mentions_tab) == 1 and mentions_tab[0]["kind"] == "mention"


def test_every_member_has_a_handle_of_their_own_that_names_them() -> None:
    """Names with brackets, punctuation or accents gave a handle that was not read back, so nobody was notified."""
    people = [
        ("u1", "Ravi K. Kumar", None, "RaviK.Kumar"),
        ("u2", "Asha Kumar (demo)", "asha@x.com", "AshaKumar"),
        ("u3", "Zo\u00eb O'Neil Jr.", None, "Zo\u00ebONeilJr"),
        ("u4", "\u674e\u4f1f", None, "\u674e\u4f1f"),
        ("u5", "Sam Lee", "sam.lee@x.com", "sam.lee"),  # two people with one name: by email, else by id
        ("u6", "sam lee", None, "samlee-u6"),
        ("u7", "(demo)", None, "user-u7"),
    ]
    members = [{"user_id": i, "name": name, "email": email} for i, name, email, _ in people]
    handles = mentions.handles(members)
    assert handles == {i: handle for i, _, _, handle in people}
    for member in members:
        text = f"ask @{handles[member['user_id']]}, please."
        assert mentions.resolve(text, members) == [member], text
    assert mentions.resolve("ask @samlee", members) == []  # could be either of them
    assert mentions.resolve("as saved before: @AshaKumar(demo)", members) == [members[1]]


def test_the_project_list_carries_run_statistics_for_the_projects_screen(world: dict[str, Any]) -> None:
    listed = world["client"].get("/api/v1/projects", headers=_as(world, "dana")).json()
    project = next(p for p in listed if p["id"] == world["pid"])

    # No run yet: the counts are zero and there is no last run (the screen shows a dash for it)
    assert project["stats"]["runs"] == 0 and project["stats"]["artifacts"] == 0
    assert project["stats"]["last_run"] is None
