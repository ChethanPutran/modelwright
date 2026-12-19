"""CoEditing (d21): comment threads on a graph, stored per graph and project, and the live-room snapshot."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from .studio_app import studio_app, template

RAVI = {"X-User": "ravi"}
OTHER = {"X-Project-Id": "p_other"}


def _graph(client: TestClient) -> str:
    graph_id: str = client.post("/api/v1/model-graphs", json={"package": template()}).json()["id"]
    return graph_id


def test_threads_replies_mentions_and_resolving(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id = _graph(client)
        url = f"/api/v1/model-graphs/{graph_id}/comments"
        assert client.get(url).json() == {"threads": [], "open_count": 0, "resolved_count": 0}

        first = client.post(url, json={"node_uid": "head", "text": "Add dropout before the head?"})
        assert first.status_code == 201, first.text
        thread = first.json()
        assert thread["number"] == 1 and thread["node_label"] == "Linear" and thread["pin_color"] == 0
        assert thread["author"]["id"] == "u_asha" and thread["author"]["initials"] == "AS"
        assert thread["resolved"] is False and thread["replies"] == []

        reply = client.post(f"{url}/{thread['id']}/replies", json={"text": "@Asha agreed, adding it"}, headers=RAVI)
        assert reply.status_code == 201
        assert reply.json()["mentions"] == ["u_asha"] and reply.json()["author"]["color"] == 1

        second = client.post(url, json={"node_uid": "fc1", "text": "@asha @nobody wider?"}, headers=RAVI).json()
        assert second["number"] == 2 and second["pin_color"] == 1 and second["mentions"] == ["u_asha"]

        listed = client.get(url).json()
        assert [t["id"] for t in listed["threads"]] == [second["id"], thread["id"]]  # latest activity first
        assert listed["open_count"] == 2 and listed["threads"][1]["replies"][0]["text"] == "@Asha agreed, adding it"

        resolved = client.patch(f"{url}/{thread['id']}", json={"resolved": True}, headers=RAVI).json()
        assert resolved["resolved"] and resolved["resolved_by"]["id"] == "u_ravi" and resolved["resolved_at"]
        assert [t["id"] for t in client.get(url).json()["threads"]] == [second["id"]]
        only_resolved = client.get(url, params={"status": "resolved"}).json()
        assert [t["id"] for t in only_resolved["threads"]] == [thread["id"]] and only_resolved["resolved_count"] == 1
        assert len(client.get(url, params={"status": "all"}).json()["threads"]) == 2
        reopened = client.patch(f"{url}/{thread['id']}", json={"resolved": False}).json()
        assert reopened["resolved"] is False and reopened["resolved_by"] is None


def test_comment_labels_follow_the_working_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id = _graph(client)
        url = f"/api/v1/model-graphs/{graph_id}/comments"
        client.post(url, json={"node_uid": "head", "text": "check"})
        package = template()
        next(n for n in package["definitions"]["Model"]["nodes"] if n["id"] == "head")["label"] = "Classifier head"
        client.put(f"/api/v1/model-graphs/{graph_id}", json={"package": package})
        assert client.get(url).json()["threads"][0]["node_label"] == "Classifier head"


def test_comments_reject_bad_input_and_stay_in_their_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id = _graph(client)
        url = f"/api/v1/model-graphs/{graph_id}/comments"
        assert client.post(url, json={"node_uid": "missing", "text": "hi"}).status_code == 422
        assert client.post(url, json={"node_uid": "head", "text": "  "}).status_code == 422
        assert client.post(url, json={"node_uid": "head", "text": "x" * 4001}).status_code == 422
        thread = client.post(url, json={"node_uid": "head", "text": "ok"}).json()
        assert client.post(f"{url}/gc_000000000000/replies", json={"text": "hi"}).status_code == 404
        assert client.patch(f"{url}/gc_000000000000", json={"resolved": True}).status_code == 404
        assert client.get(url, params={"status": "bogus"}).status_code == 422

        assert client.get(url, headers=OTHER).status_code == 404
        assert client.post(url, json={"node_uid": "head", "text": "hi"}, headers=OTHER).status_code == 404
        assert client.post(f"{url}/{thread['id']}/replies", json={"text": "x"}, headers=OTHER).status_code == 404
        assert client.patch(f"{url}/{thread['id']}", json={"resolved": True}, headers=OTHER).status_code == 404
        assert client.get("/api/v1/model-graphs/mg_000000000000/comments").status_code == 404


def test_live_room_without_an_open_room_shows_only_the_caller(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nobody has the graph open: the caller is alone. With a room open, see test_graph_live.py."""
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id = _graph(client)
        room = client.get(f"/api/v1/model-graphs/{graph_id}/live", headers=RAVI).json()
        assert room["graph_id"] == graph_id and room["revision_number"] == 1 and room["version"] == 0
        assert room["recent_changes"] == [] and room["synced"] is True
        [me] = room["participants"]
        assert me["you"] and me["user"]["id"] == "u_ravi" and me["cursor"] is None
        assert client.get(f"/api/v1/model-graphs/{graph_id}/live", headers=OTHER).status_code == 404


# --- ISS-0292: the threads are comments of the generic store ---------------------------------------------------------


def test_node_threads_are_listed_edited_and_deleted_through_the_generic_comment_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id = _graph(client)
        url = f"/api/v1/model-graphs/{graph_id}/comments"
        thread = client.post(url, json={"node_uid": "head", "text": "Add dropout?"}).json()
        reply = client.post(f"{url}/{thread['id']}/replies", json={"text": "yes"}, headers=RAVI).json()
        assert thread["can_edit"] is True and reply["can_edit"] is True  # the test principals are admins

        listed = client.get("/api/v1/comments", params={"target_kind": "model_graph", "target_id": graph_id}).json()
        assert [(c["id"], c["anchor"], c["parent_id"]) for c in listed["items"]] == [
            (thread["id"], "head", None),
            (reply["id"], "head", thread["id"]),
        ]
        assert listed["items"][0]["target"]["kind"] == "model_graph"

        edited = client.patch(f"/api/v1/comments/{thread['id']}", json={"text": "Add dropout 0.1?"})
        assert edited.status_code == 200 and edited.json()["edited_at"] is not None
        shown = client.get(url).json()["threads"][0]
        assert shown["text"] == "Add dropout 0.1?" and shown["edited_at"] is not None

        assert client.delete(f"/api/v1/comments/{reply['id']}").status_code == 204
        assert client.get(url).json()["threads"][0]["replies"] == []
        assert client.delete(f"/api/v1/comments/{thread['id']}").status_code == 204
        assert client.get(url).json() == {"threads": [], "open_count": 0, "resolved_count": 0}
        # Deleted threads keep their number, so later pins do not shift.
        again = client.post(url, json={"node_uid": "head", "text": "second try"}).json()
        assert again["number"] == 2

        events = client.get("/api/v1/comments", params={"target_kind": "model_graph", "status": "all"}).json()["items"]
        assert [c["text"] for c in events] == ["second try"]


def test_a_graph_thread_cannot_be_reached_from_another_graph_or_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        first, second = _graph(client), _graph(client)
        thread = client.post(f"/api/v1/model-graphs/{first}/comments", json={"node_uid": "head", "text": "here"}).json()
        other = f"/api/v1/model-graphs/{second}/comments"
        assert client.post(f"{other}/{thread['id']}/replies", json={"text": "x"}).status_code == 404
        assert client.patch(f"{other}/{thread['id']}", json={"resolved": True}).status_code == 404
        assert client.get(other).json()["threads"] == []
        assert (
            client.get("/api/v1/comments", params={"target_kind": "model_graph"}, headers=OTHER).json()["items"] == []
        )
        assert client.patch(f"/api/v1/comments/{thread['id']}", json={"text": "x"}, headers=OTHER).status_code == 404


def test_comments_json_files_are_moved_into_the_store_by_the_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The upgrade copies each graph's ``comments.json`` once and keeps the file as ``comments.json.migrated``."""
    import asyncio
    import json

    from backend.core.features.collaboration.store import CollaborationStore
    from backend.core.platform.config import settings
    from backend.core.platform.database import base

    app = studio_app(tmp_path, monkeypatch)  # a graph store under tmp_path/graphs
    with TestClient(app) as client:
        graph_id = _graph(client)
    legacy = [
        {
            "id": "gc_aaaaaaaaaaaa",
            "number": 1,
            "project_id": "default",
            "node_uid": "head",
            "node_label": "Linear",
            "author": {"id": "u_asha", "name": "Asha"},
            "text": "Old thread @Ravi",
            "mentions": ["u_ravi"],
            "created_at": "2026-12-01T10:00:00+00:00",
            "resolved": True,
            "resolved_by": {"id": "u_ravi", "name": "Ravi"},
            "resolved_at": "2026-12-02T10:00:00+00:00",
            "replies": [
                {
                    "id": "cr_bbbbbbbbbbbb",
                    "author": {"id": "u_ravi", "name": "Ravi"},
                    "text": "Done",
                    "mentions": [],
                    "created_at": "2026-12-01T11:00:00+00:00",
                }
            ],
        }
    ]
    folder = tmp_path / "graphs" / graph_id
    (folder / "comments.json").write_text(json.dumps(legacy))
    monkeypatch.setattr(settings, "MODEL_STORAGE_PATH", tmp_path)
    url = f"sqlite+aiosqlite:///{tmp_path / 'fresh.db'}"
    monkeypatch.setattr(settings, "RUN_STORE_URL", url)

    async def migrate_and_read() -> list[dict[str, object]]:
        store = CollaborationStore(url)
        try:
            await store.ready()
            await base.migrate_engine(store._engine)  # a second run copies nothing twice
            return await store.list_comments("default", "model_graph", graph_id)
        finally:
            await store.close()

    rows = asyncio.run(migrate_and_read())
    assert [(r["id"], r["parent_id"], r["anchor"], r["author_id"]) for r in rows] == [
        ("gc_aaaaaaaaaaaa", None, "head", "u_asha"),
        ("cr_bbbbbbbbbbbb", "gc_aaaaaaaaaaaa", "head", "u_ravi"),
    ]
    assert rows[0]["resolved_by_id"] == "u_ravi" and rows[0]["resolved_at"] is not None
    assert rows[0]["mentions"] == [{"id": "u_ravi", "name": "Ravi", "initials": "RA"}]
    assert not (folder / "comments.json").exists() and (folder / "comments.json.migrated").exists()
