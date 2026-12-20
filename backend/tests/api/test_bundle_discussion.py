"""ISS-0290: notes and comments travel in a bundle and are replayed on import, with authors mapped or marked imported."""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.api.routes.model_studio import get_model_studio_controller
from backend.core.features.bundles import service

from .test_bundle_imports import RUN_ID, _apply, _job, _project, _upload, client  # noqa: F401


@pytest.fixture(autouse=True)
def _graphs_of_this_test(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """The comment routes look graphs up through the studio controller, whose store is made at import time."""
    monkeypatch.setattr(get_model_studio_controller(), "store", service.graph_store())


def _export_with_discussion(client: TestClient, groups: list[str] | None = None) -> bytes:
    chosen = groups if groups is not None else ["model_graph", "dataset_version", "run_record", "comments"]
    accepted = client.post("/api/v1/bundles/exports", json={"groups": chosen, "items": []}).json()
    service.exports.wait(accepted["export_id"])
    return client.get(f"/api/v1/bundles/exports/{accepted['export_id']}/download").content


def _say(client: TestClient, kind: str, target_id: str, text: str, parent: str | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"text": text}
    body.update({"parent_id": parent} if parent else {"target": {"kind": kind, "id": target_id}})
    response = client.post("/api/v1/comments", json=body)
    assert response.status_code == 201, response.text
    return dict(response.json())


def _seed(client: TestClient) -> dict[str, Any]:
    [graph] = service.graph_store().list("default")
    note = client.put("/api/v1/notes/project/default", json={"markdown": "# Plan\nship it"})
    assert note.status_code == 200, note.text
    run_note = client.put(f"/api/v1/notes/run/{RUN_ID}", json={"markdown": "good run"})
    assert run_note.status_code == 200
    top = _say(client, "run", RUN_ID, "why did loss spike?")
    reply = _say(client, "run", RUN_ID, "learning rate", parent=top["id"])
    client.patch(f"/api/v1/comments/{top['id']}", json={"resolved": True})
    on_graph = _say(client, "model_graph", graph["id"], "wider head?")
    gone = _say(client, "project", "default", "scratch that")
    client.delete(f"/api/v1/comments/{gone['id']}")
    return {"top": top, "reply": reply, "graph": graph, "on_graph": on_graph}


def test_the_export_offers_notes_and_comments_as_one_group_and_carries_them(client: TestClient) -> None:
    empty = {g["kind"]: g for g in client.get("/api/v1/bundles/export-preview").json()["groups"]}["comments"]
    assert empty["size_bytes"] == 0 and empty["items"] == [] and empty["count"] is None
    seeded = _seed(client)
    preview = client.get("/api/v1/bundles/export-preview").json()
    group = {g["kind"]: g for g in preview["groups"]}["comments"]
    assert group["label"] == "Notes and comments" and group["items"] == [] and group["size_bytes"] > 0
    assert not any("comments" in line for line in preview["excluded"])

    with zipfile.ZipFile(io.BytesIO(_export_with_discussion(client))) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        record = json.loads(archive.read("items/comments/project/record.json"))
    assert "comments:project" in [i["key"] for i in manifest["items"]]
    assert sorted(n["target_kind"] for n in record["notes"]) == ["project", "run"]
    texts = {c["id"]: c["text"] for c in record["comments"]}
    assert texts[seeded["top"]["id"]] == "why did loss spike?" and texts[seeded["reply"]["id"]] == "learning rate"
    assert "scratch that" not in json.dumps(record)  # a deleted comment with no live reply is not carried

    without = zipfile.ZipFile(io.BytesIO(_export_with_discussion(client, ["model_graph"])))
    assert "items/comments/project/record.json" not in without.namelist()


def test_importing_into_another_project_replays_notes_and_comments_on_the_imported_objects(
    client: TestClient,
) -> None:
    seeded = _seed(client)
    bundle = _export_with_discussion(client)
    other = _project(client, "Copy")
    project_id = other["X-Project-Id"]
    preview = _upload(client, bundle, other).json()
    item = next(i for i in preview["items"] if i["kind"] == "comments")
    assert item["status"] == "new" and item["default_resolution"] == "keep"

    job = _job(_apply(client, preview["import_id"], {"resolutions": {}}, other)["job_id"])
    assert job is not None and job["status"] == "completed", job
    assert job["metrics"] == {"imported": 3, "skipped": 1, "failed": 0}  # graph, run, comments; the dataset has no data

    [graph] = service.graph_store().list(project_id)
    assert graph["id"] != seeded["graph"]["id"]
    listed = client.get("/api/v1/comments", params={"status": "all"}, headers=other).json()["items"]
    by_text = {c["text"]: c for c in listed}
    assert set(by_text) == {"why did loss spike?", "learning rate", "wider head?"}
    # The run was renamed on import (its id was taken), so its thread follows it; the graph thread follows its graph.
    new_run = by_text["why did loss spike?"]["target"]["id"]
    assert new_run != RUN_ID and by_text["learning rate"]["parent_id"] == by_text["why did loss spike?"]["id"]
    assert by_text["wider head?"]["target"]["id"] == graph["id"]
    assert by_text["why did loss spike?"]["resolved"] is True and by_text["why did loss spike?"]["resolved_at"]
    # Nobody on the target project is the author: shown by name, marked imported, linked to no account.
    author = by_text["wider head?"]["author"]
    assert author["name"].endswith("(imported)") and author["user_id"].startswith("imported:")
    assert client.get(f"/api/v1/notes/project/{project_id}", headers=other).json()["markdown"] == "# Plan\nship it"
    assert client.get(f"/api/v1/notes/run/{new_run}", headers=other).json()["markdown"] == "good run"
    # The source project is untouched.
    assert len(client.get("/api/v1/comments", params={"status": "all"}).json()["items"]) == 3
    assert [c["id"] for c in listed if c["id"] in {seeded["top"]["id"], seeded["reply"]["id"]}] == []  # new ids: taken


def test_importing_twice_adds_nothing_and_keep_or_replace_decide_the_notes(client: TestClient) -> None:
    _seed(client)
    bundle = _export_with_discussion(client)
    # Into the project it came from: every comment is already there.
    preview = _upload(client, bundle).json()
    item = next(i for i in preview["items"] if i["kind"] == "comments")
    assert item["status"] == "exists_other_version" and "comment" in item["existing_label"]
    client.put("/api/v1/notes/project/default", json={"markdown": "changed since"})
    job = _job(_apply(client, preview["import_id"], {"resolutions": {}}, {})["job_id"])
    assert job is not None and job["metrics"]["imported"] == 0 and job["metrics"]["failed"] == 0  # all skipped
    assert "not imported" in job["summary"]
    assert len(client.get("/api/v1/comments", params={"status": "all"}).json()["items"]) == 3
    assert client.get("/api/v1/notes/project/default").json()["markdown"] == "changed since"  # keep: not overwritten

    again = _upload(client, bundle).json()
    key = next(i["key"] for i in again["items"] if i["kind"] == "comments")
    replaced = _job(_apply(client, again["import_id"], {"resolutions": {key: "replace"}}, {})["job_id"])
    assert replaced is not None and replaced["metrics"]["imported"] == 1  # the item: the notes were written again
    assert client.get("/api/v1/notes/project/default").json()["markdown"] == "# Plan\nship it"
    assert len(client.get("/api/v1/comments", params={"status": "all"}).json()["items"]) == 3

    third = _upload(client, bundle).json()
    key = next(i["key"] for i in third["items"] if i["kind"] == "comments")
    refused = _job(_apply(client, third["import_id"], {"resolutions": {key: "rename"}}, {})["job_id"])
    assert refused is not None and refused["metrics"]["failed"] == 1 and "choose keep or replace" in refused["summary"]


def test_comments_on_objects_the_project_lacks_are_skipped_and_counted(client: TestClient) -> None:
    _seed(client)
    bundle = _export_with_discussion(client, ["comments"])  # no run, graph or dataset travels with it
    other = _project(client, "Partial")
    preview = _upload(client, bundle, other).json()
    job = _job(_apply(client, preview["import_id"], {"resolutions": {}}, other)["job_id"])
    assert job is not None and job["status"] == "completed", job
    # Only the project's own note can land; the run, graph and their threads have nothing to attach to.
    assert client.get("/api/v1/comments", params={"status": "all"}, headers=other).json()["items"] == []
    assert (
        client.get(f"/api/v1/notes/project/{other['X-Project-Id']}", headers=other).json()["markdown"]
        == "# Plan\nship it"
    )
    assert "not imported" in job["summary"]
