"""Classroom routes: the course, assignments, students' progress, results, submissions linked to runs, bundles."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from first_party_plugins import without_plugin_entries
from modelwright_classroom.service import ClassroomService

from backend.api.routes import classroom as classroom_routes
from backend.core.features.bundles.service import BundleExports
from backend.core.features.classroom import get_classroom_store, reset_classroom_store
from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import store as identity
from backend.main import app

RUN_ID = "c1d2e3f4-0000-4000-8000-0000000000a1"


async def _fake_runs(execution_id: str) -> dict[str, Any] | None:
    if execution_id != RUN_ID:
        return None
    return {
        "execution_id": RUN_ID,
        "steps": [
            {"type": "training", "metric_series": [{"epoch": 1, "val_loss": 1.6}, {"epoch": 2, "val_loss": 1.38}]}
        ],
    }


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    asyncio.run(reset_classroom_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "API_TOKENS", "")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    app.dependency_overrides[classroom_routes.get_classroom_service] = lambda: ClassroomService(
        get_classroom_store(), _fake_runs
    )
    yield TestClient(app)
    app.dependency_overrides.clear()
    asyncio.run(reset_classroom_store())
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())


ASSIGNMENT = {
    "title": "Assignment 3",
    "brief": "Replace LayerNorm with RMSNorm",
    "starting_point": "GPT decoder",
    "due_at": "2027-01-09T23:59:00+05:30",
    "gpu_quota_hours": 2.0,
    "metric": {"name": "val_loss", "label": "Val loss", "direction": "min"},
    "baseline_value": 1.62,
}


def _setup(client: TestClient, headers: dict[str, str] | None = None) -> str:
    assert (
        client.put("/api/v1/classroom", json={"code": "DL 501", "title": "Transformers"}, headers=headers).status_code
        == 200
    )
    created = client.post("/api/v1/classroom/assignments", json=ASSIGNMENT, headers=headers)
    assert created.status_code == 201, created.text
    return str(created.json()["id"])


def test_classroom_is_404_until_set_up_then_lists_assignments(client: TestClient) -> None:
    assert client.get("/api/v1/classroom").status_code == 404
    assignment_id = _setup(client)
    course = client.get("/api/v1/classroom").json()
    assert course["code"] == "DL 501" and course["viewer_role"] == "instructor" and course["student_count"] == 0
    assert [a["id"] for a in course["assignments"]] == [assignment_id]


def test_students_progress_results_and_stats(client: TestClient) -> None:
    assignment_id = _setup(client)
    for uid, name in (("u1", "Ananya"), ("u2", "Rohan"), ("u3", "Divya")):
        assert client.post("/api/v1/classroom/students", json={"user_id": uid, "name": name}).status_code == 204
    url = f"/api/v1/classroom/assignments/{assignment_id}/submission"
    done = client.put(
        url, json={"user_id": "u1", "execution_id": RUN_ID, "model_name": "rms", "gpu_hours_used": 1.4, "submit": True}
    )
    assert done.status_code == 200, done.text
    assert done.json()["metric_value"] == 1.38 and done.json()["status"] == "submitted"  # read from the run
    client.put(url, json={"user_id": "u2", "metric_value": 1.7, "gpu_hours_used": 0.5})

    stats = client.get(f"/api/v1/classroom/assignments/{assignment_id}").json()["stats"]
    assert (stats["total"], stats["submitted"], stats["in_progress"], stats["not_started"]) == (3, 1, 1, 1)
    assert stats["best_value"] == 1.38

    page = client.get(f"/api/v1/classroom/assignments/{assignment_id}/students?limit=2").json()
    assert (
        [s["name"] for s in page["items"]] == ["Ananya", "Rohan"] and page["next_cursor"] == "2" and page["total"] == 3
    )
    rest = client.get(f"/api/v1/classroom/assignments/{assignment_id}/students?limit=2&cursor=2&sort=name").json()
    assert [s["name"] for s in rest["items"]] == ["Rohan"] and rest["next_cursor"] is None
    assert client.get(f"/api/v1/classroom/assignments/{assignment_id}/students?sort=bogus").status_code == 400

    results = client.get(f"/api/v1/classroom/assignments/{assignment_id}/results").json()
    assert results == [{"user_id": "u1", "name": "Ananya", "value": 1.38, "execution_id": RUN_ID}]


def test_submission_with_unknown_run_is_404(client: TestClient) -> None:
    assignment_id = _setup(client)
    response = client.put(
        f"/api/v1/classroom/assignments/{assignment_id}/submission", json={"execution_id": "nope", "submit": True}
    )
    assert response.status_code == 404


def test_classroom_is_scoped_to_the_project(client: TestClient) -> None:
    _setup(client)
    other = client.post("/api/v1/projects", json={"name": "Other"}).json()
    assert client.get("/api/v1/classroom", headers={"X-Project-Id": other["id"]}).status_code == 404


def test_bundles_publish_only_finished_exports_of_the_project(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(client)
    export = {"id": "bx_aaaaaa", "project_id": "default", "status": "ready", "file_name": "a3.mwbundle"}
    monkeypatch.setattr(BundleExports, "get", lambda self, export_id, project_id: export)
    published = client.post("/api/v1/classroom/bundles", json={"export_id": "bx_aaaaaa", "title": "A3 starter"})
    assert published.status_code == 201 and published.json()["file_name"] == "a3.mwbundle"
    assert [b["title"] for b in client.get("/api/v1/classroom/bundles").json()] == ["A3 starter"]
    export["status"] = "building"
    assert client.post("/api/v1/classroom/bundles", json={"export_id": "bx_aaaaaa", "title": "x"}).status_code == 409
    starter = client.post(
        "/api/v1/classroom/assignments", json={**ASSIGNMENT, "starter_bundle_id": published.json()["id"]}
    ).json()
    assert starter["starter_bundle"]["title"] == "A3 starter"


def test_without_the_plugin_the_course_is_kept_and_the_routes_name_it(client: TestClient) -> None:
    _setup(client)
    app.dependency_overrides.clear()  # the real dependency, which looks for the plugin
    with without_plugin_entries("feature"):
        refused = client.get("/api/v1/classroom")
        assert refused.status_code == 501
        assert refused.json()["detail"] == (
            "Classroom is not available: install or enable the Classroom plugin on the Plugins screen"
        )
        assert client.put("/api/v1/classroom", json={"code": "X", "title": "Y"}).status_code == 501
    assert len(client.get("/api/v1/classroom").json()["assignments"]) == 1
