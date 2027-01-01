"""Live co-editing room (d21 CoEditing, ISS-0121): two WebSocket clients on one graph."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.api.routes import model_studio as routes
from backend.core.engines.model_studio.config import MODEL_STUDIO
from backend.core.engines.model_studio.live_ops import GraphOp, LiveOpError, apply_ops, changes, check_batch

from .studio_app import studio_app, template

ASHA = {"X-User": "asha"}
RAVI = {"X-User": "ravi"}
MAX_FRAMES = 50


def _graph(client: TestClient) -> str:
    graph_id: str = client.post("/api/v1/model-graphs", json={"package": template()}).json()["id"]
    return graph_id


def _url(graph_id: str) -> str:
    return f"/api/v1/model-graphs/{graph_id}/live"


def _until(ws: Any, kind: str, check: Any = None) -> dict[str, Any]:
    """The next frame of a type (and matching ``check``), skipping the presence updates in between."""
    for _ in range(MAX_FRAMES):
        frame: dict[str, Any] = ws.receive_json()
        if frame["type"] == kind and (check is None or check(frame)):
            return frame
    raise AssertionError(f"no {kind} frame")


def _fast_saves() -> None:
    routes._controller.live.config = MODEL_STUDIO.model_copy(update={"live_save_seconds": 0})


def _set(node: str, param: str, value: Any, base: int, op_id: str = "c1") -> dict[str, Any]:
    ops = [{"op": "set_param", "node": node, "param": param, "value": value}]
    return {"type": "ops", "base_version": base, "client_op_id": op_id, "ops": ops}


def test_join_presence_cursor_and_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id = _graph(client)
        with client.websocket_connect(_url(graph_id), headers=ASHA) as asha:
            first = _until(asha, "room")
            assert first["version"] == 0 and first["package"]["definitions"]["Model"]["nodes"]
            [me] = first["room"]["participants"]
            assert me["you"] and me["user"]["id"] == "u_asha" and me["user"]["initials"] == "AS"

            with client.websocket_connect(_url(graph_id), headers=RAVI) as ravi:
                joined = _until(ravi, "room")["room"]["participants"]
                assert {p["user"]["id"]: p["you"] for p in joined} == {"u_asha": False, "u_ravi": True}
                colours = {p["user"]["id"]: p["user"]["color"] for p in joined}
                assert colours["u_asha"] != colours["u_ravi"]
                seen = _until(asha, "presence", lambda f: len(f["participants"]) == 2)["participants"]
                assert [p["user"]["id"] for p in seen if not p["you"]] == ["u_ravi"]

                ravi.send_json({"type": "cursor", "cursor": {"x": 640, "y": 150}})
                ravi.send_json({"type": "select", "node_uid": "head", "editing": True})
                tagged = _until(asha, "presence", lambda f: any(p["node_uid"] == "head" for p in f["participants"]))[
                    "participants"
                ]
                other = next(p for p in tagged if p["user"]["id"] == "u_ravi")
                assert other["cursor"] == {"x": 640.0, "y": 150.0} and other["editing"] is True

                snapshot = client.get(_url(graph_id), headers=ASHA).json()
                assert {p["user"]["id"] for p in snapshot["participants"]} == {"u_asha", "u_ravi"}

            gone = _until(asha, "presence", lambda f: len(f["participants"]) == 1)
            assert gone["participants"][0]["user"]["id"] == "u_asha"


def test_edit_applies_broadcasts_and_saves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id = _graph(client)
        _fast_saves()
        with (
            client.websocket_connect(_url(graph_id), headers=ASHA) as asha,
            client.websocket_connect(_url(graph_id), headers=RAVI) as ravi,
        ):
            _until(asha, "room")
            _until(ravi, "room")
            asha.send_json(_set("head", "out_features", 2, base=0))
            ack = _until(asha, "ops")
            assert ack["version"] == 1 and ack["client_op_id"] == "c1" and ack["author"]["id"] == "u_asha"
            seen = _until(ravi, "ops")
            assert seen["ops"] == [{"op": "set_param", "node": "head", "param": "out_features", "value": 2}]
            [change] = seen["changes"]
            assert (change["node_uid"], change["setting"], change["before"], change["after"]) == (
                "head",
                "out_features",
                "1",
                "2",
            )

            def saved_features() -> int:
                stored = client.get(f"/api/v1/model-graphs/{graph_id}").json()["package"]
                return int(next(n for n in stored["definitions"]["Model"]["nodes"] if n["id"] == "head")["params"]["out_features"])

            deadline = time.monotonic() + 5  # the edit is sent to everyone just before the working copy is written
            while saved_features() != 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert saved_features() == 2

            room = client.get(_url(graph_id), headers=RAVI).json()
            assert room["version"] == 1 and room["validated_by_server"] is True
            assert [c["author"]["id"] for c in room["recent_changes"]] == ["u_asha"]
            assert client.get(_url(graph_id), headers=ASHA).json()["recent_changes"] == []  # only others' changes

        def saved_revisions() -> list[dict[str, Any]]:
            return list(client.get(f"/api/v1/model-graphs/{graph_id}/revisions").json())

        deadline = time.monotonic() + 5  # the revision is saved by a task that starts after the working copy is written
        while len(saved_revisions()) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        revisions = saved_revisions()
        assert len(revisions) == 2 and revisions[0]["author"]["id"] == "u_asha"  # saved as a revision


def test_stale_batches_rebase_conflict_or_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id = _graph(client)
        with (
            client.websocket_connect(_url(graph_id), headers=ASHA) as asha,
            client.websocket_connect(_url(graph_id), headers=RAVI) as ravi,
        ):
            _until(asha, "room")
            _until(ravi, "room")
            asha.send_json(_set("head", "out_features", 2, base=0))
            _until(asha, "ops")
            _until(ravi, "ops")

            # Stale but on another field: rebased onto version 1, no conflict.
            ravi.send_json(_set("fc1", "out_features", 32, base=0, op_id="r1"))
            assert _until(ravi, "ops")["version"] == 2

            # Stale and on the field Asha changed at version 1: last writer wins and both are told.
            ravi.send_json(_set("head", "out_features", 3, base=0, op_id="r2"))
            assert _until(ravi, "ops")["version"] == 3
            conflict = _until(asha, "conflict")
            assert conflict["node_uid"] == "head" and conflict["setting"] == "out_features"
            assert conflict["winner"]["id"] == "u_ravi" and conflict["overwritten"]["id"] == "u_asha"
            assert _until(ravi, "conflict")["version"] == 3

            # A whole package based on an old version, a version from the future, a broken graph: refused.
            whole = {
                "type": "ops",
                "base_version": 1,
                "client_op_id": "r3",
                "ops": [{"op": "replace_package", "value": template()}],
            }
            ravi.send_json(whole)
            refused = _until(ravi, "rejected")
            assert refused["code"] == "stale" and refused["client_op_id"] == "r3" and refused["version"] == 3
            ravi.send_json(_set("head", "out_features", 4, base=9))
            assert _until(ravi, "rejected")["code"] == "stale"
            ravi.send_json(
                {"type": "ops", "base_version": 3, "ops": [{"op": "add_edge", "src": "ghost:out", "dst": "head:x"}]}
            )
            assert _until(ravi, "rejected")["code"] == "structure"
            ravi.send_json(_set("nope", "out_features", 4, base=3))
            assert _until(ravi, "rejected")["code"] == "invalid"
            ravi.send_json({"type": "ops", "base_version": 3, "ops": [{"op": "explode"}]})
            assert _until(ravi, "rejected")["code"] == "invalid"

            head = next(
                n
                for n in client.get(f"/api/v1/model-graphs/{graph_id}").json()["package"]["definitions"]["Model"][
                    "nodes"
                ]
                if n["id"] == "head"
            )
            assert head["params"]["out_features"] == 3


def test_socket_needs_the_edit_role_and_the_graphs_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id = _graph(client)
        with pytest.raises(WebSocketDisconnect) as viewer:
            with client.websocket_connect(_url(graph_id), headers={**RAVI, "X-Role": "viewer"}) as ws:
                ws.receive_json()
        assert viewer.value.code == 1008
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(_url(graph_id) + "?project=p_other", headers=RAVI) as ws:
                ws.receive_json()
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(_url("mg_000000000000"), headers=RAVI) as ws:
                ws.receive_json()
        with client.websocket_connect(_url(graph_id), headers={**RAVI, "X-Role": "developer"}) as ws:
            assert _until(ws, "room")["room"]["graph_id"] == graph_id


def test_comment_writes_and_rest_saves_reach_the_room(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id = _graph(client)
        with client.websocket_connect(_url(graph_id), headers=ASHA) as asha:
            _until(asha, "room")
            url = f"/api/v1/model-graphs/{graph_id}/comments"
            thread = client.post(url, json={"node_uid": "head", "text": "@Asha dropout?"}, headers=RAVI).json()
            pushed = _until(asha, "comment")
            assert pushed["event"] == "added" and pushed["comment"]["id"] == thread["id"]
            client.post(f"{url}/{thread['id']}/replies", json={"text": "yes"})
            replied = _until(asha, "comment")
            assert replied["event"] == "replied" and len(replied["comment"]["replies"]) == 1
            client.patch(f"{url}/{thread['id']}", json={"resolved": True}, headers=RAVI)
            assert _until(asha, "comment")["event"] == "resolved"

            package = template()
            package["name"] = "renamed"
            client.put(f"/api/v1/model-graphs/{graph_id}", json={"package": package}, headers=RAVI)
            replaced = _until(asha, "ops")
            assert replaced["ops"][0]["op"] == "replace_package" and replaced["author"]["id"] == "u_ravi"


def test_ops_apply_lenient_everywhere_and_report_changes() -> None:
    package = template()
    removed = apply_ops(package, [GraphOp(op="remove_node", node="drop")])
    assert all(n["id"] != "drop" for n in removed["definitions"]["Model"]["nodes"])
    assert all("drop" not in e["src"] + e["dst"] for e in removed["definitions"]["Model"]["edges"])
    late = [GraphOp(op="set_param", node="drop", param="p", value=0.2)]
    with pytest.raises(LiveOpError):
        apply_ops(removed, late)
    assert apply_ops(removed, late, strict=False) == removed  # skipped the same way in every room
    found = changes(package, removed, {"id": "u_asha", "name": "Asha"})
    assert {(c["node_uid"], c["after"]) for c in found} == {("drop", "removed"), ("fc2", "rewired")}
    with pytest.raises(LiveOpError) as broken:
        check_batch(package, apply_ops(package, [GraphOp(op="add_edge", src="act1:out", dst="fc1:x")]))
    assert broken.value.code == "structure"
