"""Automations over the real stores and a fake platform: CRUD, Run now, one pass of the scheduler, and what the platform
says and keeps without the plugin."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from api.test_studio_home import API, _other_project, client  # noqa: F401 (client is a fixture)
from fastapi.testclient import TestClient
from first_party_plugins import without_plugin_entries
from modelwright_automations.service import AutomationService

from backend.api.routes import automations as automation_routes
from backend.core.features.automations import get_automation_store, reset_automation_store, scheduler_pass
from backend.dependencies import studio as studio_deps


class FakePlatform:
    """Runs and pipelines in memory; records started pipelines and promotions."""

    def __init__(self) -> None:
        self.run_list: list[dict[str, Any]] = []
        self.started: list[str] = []
        self.promoted: list[tuple[str, str]] = []

    async def runs(self, project_id: str) -> list[dict[str, Any]]:
        return list(self.run_list)

    async def run(self, execution_id: str) -> dict[str, Any] | None:
        return next((r for r in self.run_list if r["execution_id"] == execution_id), None)

    async def pipelines(self, project_id: str) -> dict[str, str]:
        return {"pl_1": "nightly"}

    async def datasets(self, project_id: str) -> list[dict[str, Any]]:
        return []

    async def item_count(self, meta: dict[str, Any]) -> int | None:
        return None

    async def quality_problems(self, meta: dict[str, Any]) -> list[str]:
        return []

    async def start_pipeline(self, project_id: str, pipeline_id: str, run_as: str) -> str:
        execution_id = f"e{len(self.started) + 1}"
        self.started.append(pipeline_id)
        self.run_list.insert(
            0, {"execution_id": execution_id, "pipeline_id": pipeline_id, "status": "running", "run_number": 7}
        )
        return execution_id

    async def promote_if_better(
        self, project_id: str, execution_id: str, model_name: str, metric: str
    ) -> tuple[str, str]:
        self.promoted.append((execution_id, model_name))
        return "promoted", "Promoted v2"


PLATFORM = FakePlatform()


@pytest.fixture
def automations(client: TestClient) -> Iterator[TestClient]:
    asyncio.run(reset_automation_store())
    PLATFORM.__init__()  # type: ignore[misc]
    app: Any = client.app
    app.include_router(automation_routes.router, prefix=API)
    app.dependency_overrides[studio_deps.get_automation_service] = lambda: AutomationService(
        get_automation_store(),
        PLATFORM,  # type: ignore[arg-type]
    )
    yield client
    asyncio.run(reset_automation_store())


WRITE = {
    "name": "Nightly",
    "enabled": True,
    "trigger": {"type": "schedule", "config": {"cron": "0 2 * * *"}},
    "conditions": [{"type": "no_active_run", "config": {"pipeline_id": "pl_1"}}],
    "actions": [
        {"type": "run_pipeline", "config": {"pipeline_id": "pl_1"}},
        {"type": "promote_if_better", "config": {"model_name": "retina"}},
        {"type": "notify", "config": {}},
    ],
}


def test_automations_pick_the_deployment_from_a_list(automations: TestClient) -> None:
    catalog = automations.get(f"{API}/automations/catalog").json()
    specs = [spec for kind in ("triggers", "conditions", "actions") for spec in catalog[kind]]
    fields = [f for spec in specs for f in spec["fields"] if f["key"] == "deployment_id"]
    assert fields and {f["type"] for f in fields} == {"select"}


def test_automation_crud_with_revisions_and_project_isolation(automations: TestClient) -> None:
    catalog = automations.get(f"{API}/automations/catalog").json()
    assert {t["id"] for t in catalog["triggers"] if not t["disabled"]} == {
        "schedule",
        "run_completed",
        "dataset_change",
        "target_not_met",
        "drift",
        "dependency_changed",
    }
    created = automations.post(f"{API}/automations", json=WRITE)
    assert created.status_code == 201, created.text
    automation = created.json()
    assert automation["trigger"]["config_labels"]["cron"].startswith("day at 02:00")
    assert len(automation["next_checks"]) == 3 and automation["actions"][0]["summary"] == "Run pipeline nightly"
    path = f"{API}/automations/{automation['id']}"
    saved = automations.put(path, json={**WRITE, "name": "Nightly 2", "base_revision": 1})
    assert saved.status_code == 200 and saved.json()["revision"] == 2
    assert automations.put(path, json={**WRITE, "base_revision": 1}).status_code == 409
    paused = automations.patch(path, json={"enabled": False}).json()
    assert paused["status"] == "paused" and paused["revision"] == 3  # an open editor follows it (ISS-0463)
    elsewhere = {"X-Project-Id": _other_project(automations)}
    assert automations.get(path, headers=elsewhere).status_code == 404
    assert automations.get(f"{API}/automations", headers=elsewhere).json() == []
    bad = {**WRITE, "trigger": {"type": "webhook", "config": {}}}
    assert automations.post(f"{API}/automations", json=bad).status_code == 400
    bad_cron = {**WRITE, "trigger": {"type": "schedule", "config": {"cron": "every day"}}}
    assert automations.post(f"{API}/automations", json=bad_cron).status_code == 400
    assert automations.delete(path).status_code == 204
    assert automations.get(path).status_code == 404


def test_an_automation_must_name_a_pipeline_and_dataset_that_exist(automations: TestClient) -> None:
    """ISS-0271: the references are looked up in the project when the automation is saved, not when it fires."""
    ghost = {**WRITE, "actions": [{"type": "run_pipeline", "config": {"pipeline_id": "pl_nope"}}]}
    refused = automations.post(f"{API}/automations", json=ghost)
    assert refused.status_code == 400 and "pipeline that does not exist" in refused.json()["detail"]
    assert "pl_nope" in refused.json()["detail"] and automations.get(f"{API}/automations").json() == []
    condition = {**WRITE, "conditions": [{"type": "no_active_run", "config": {"pipeline_id": "pl_gone"}}]}
    assert "condition" in automations.post(f"{API}/automations", json=condition).json()["detail"]
    trigger = {**WRITE, "trigger": {"type": "dataset_change", "config": {"dataset_id": "ds_nope", "min_new_rows": 5}}}
    assert "dataset that does not exist" in automations.post(f"{API}/automations", json=trigger).json()["detail"]

    created = automations.post(f"{API}/automations", json=WRITE).json()  # the known pipeline is accepted
    path = f"{API}/automations/{created['id']}"
    stale = automations.put(path, json={**ghost, "base_revision": 1})
    assert stale.status_code == 400 and "pl_nope" in stale.json()["detail"]
    assert automations.get(path).json()["revision"] == 1


def test_run_now_starts_the_pipeline_and_finishes_after_it(automations: TestClient) -> None:
    automation = automations.post(f"{API}/automations", json=WRITE).json()
    runs_path = f"{API}/automations/{automation['id']}/runs"
    run = automations.post(runs_path)
    assert run.status_code == 202, run.text
    assert run.json()["result"] == "running" and run.json()["execution_id"] == "e1" and run.json()["run_number"] == 7
    skipped = automations.post(runs_path).json()  # the first run is still active
    assert skipped["result"] == "skipped"
    service = AutomationService(get_automation_store(), PLATFORM)
    PLATFORM.run_list[0].update(status="completed", ended_at=datetime.now(UTC).isoformat())
    asyncio.run(service.tick())
    history = automations.get(runs_path).json()["items"]
    assert [r["result"] for r in history] == ["skipped", "promoted"]
    assert PLATFORM.promoted == [("e1", "retina")]
    notes = automations.get(f"{API}/notifications").json()
    [note] = [n for n in notes["items"] if n["kind"] == "automation_finished"]
    assert note["text"] == "Promoted v2" and note["target"] == {"kind": "run", "id": "e1", "label": "Nightly"}


def test_scheduler_fires_due_schedules_and_finished_runs(automations: TestClient) -> None:
    schedule = {**WRITE, "conditions": [], "actions": [{"type": "notify", "config": {}}]}
    automation = automations.post(f"{API}/automations", json=schedule).json()
    on_run = {
        **schedule,
        "name": "After a run",
        "trigger": {"type": "run_completed", "config": {"pipeline_id": "pl_1", "outcome": "failed"}},
    }
    second = automations.post(f"{API}/automations", json=on_run).json()
    service = AutomationService(get_automation_store(), PLATFORM)
    now = datetime.now(UTC)
    assert asyncio.run(service.tick(now)) == 0  # nothing due yet
    PLATFORM.run_list.append(
        {
            "execution_id": "e9",
            "pipeline_id": "pl_1",
            "status": "failed",
            "run_number": 9,
            "ended_at": (now + timedelta(minutes=1)).isoformat(),
        }
    )
    assert asyncio.run(service.tick(now + timedelta(days=1, minutes=1))) == 2
    first_runs = automations.get(f"{API}/automations/{automation['id']}/runs").json()["items"]
    assert first_runs[0]["result"] == "succeeded" and first_runs[0]["trigger_summary"].startswith("Scheduled")
    second_runs = automations.get(f"{API}/automations/{second['id']}/runs").json()["items"]
    assert second_runs[0]["trigger_summary"] == "Run #9 failed"


def test_without_the_plugin_automations_are_kept_and_nothing_fires(
    automations: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    created = automations.post(f"{API}/automations", json=WRITE).json()
    app: Any = automations.app
    app.dependency_overrides.pop(studio_deps.get_automation_service)  # the real dependency looks for the plugin

    def never(feature: Any) -> Any:
        raise AssertionError("no service without the plugin")

    with without_plugin_entries("feature"), caplog.at_level(logging.WARNING):
        refused = automations.get(f"{API}/automations")
        assert refused.status_code == 501
        assert refused.json()["detail"] == (
            "Automations is not available: install or enable the Automations plugin on the Plugins screen"
        )
        warned = asyncio.run(scheduler_pass(get_automation_store(), never))
        assert warned and "1 enabled automation(s) do not run" in caplog.text
        caplog.clear()
        assert asyncio.run(scheduler_pass(get_automation_store(), never, warned)) and not caplog.text  # said once
    kept = asyncio.run(get_automation_store().list_automations("default"))
    assert [a["id"] for a in kept] == [created["id"]] and kept[0]["last_fired_at"] is None


def test_the_scheduler_uses_the_plugin_as_soon_as_it_is_there(automations: TestClient) -> None:
    passes: list[str] = []

    class Service:
        async def tick(self) -> int:
            passes.append("tick")
            return 0

    assert asyncio.run(scheduler_pass(get_automation_store(), lambda feature: Service(), True)) is False  # type: ignore[arg-type,return-value]
    assert passes == ["tick"]
