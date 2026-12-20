"""ISS-0291 (per-user notification settings) and ISS-0293 (stored notifications for a deployment turning unhealthy,
a sweep ending and a Hub import ending), with authentication on and real stores."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from sweeps.test_sweeps import FakeRecipes, FakeRuns, _body

from backend.core.features.collaboration import events, kinds
from backend.core.features.collaboration.store import CollaborationStore
from backend.core.features.monitoring.collector import MetricsCollector, unhealthy_reason
from backend.core.features.stages import data_jobs
from backend.core.features.sweeps import SweepService, SweepStore
from backend.dependencies import ship
from backend.dependencies import training as training_deps

from .test_collaboration import _as, _comment, _notes_of, world  # noqa: F401

URL = "/api/v1/notification-settings"


def test_settings_list_every_kind_and_are_stored_per_user(world: dict[str, Any]) -> None:
    client = world["client"]
    first = client.get(URL, headers=_as(world, "ravi")).json()["kinds"]
    assert [k["kind"] for k in first] == list(kinds.KINDS)
    assert all(k["enabled"] for k in first) and {"group", "label", "description"} <= set(first[0])
    assert {"deployment_unhealthy", "sweep_failed", "import_finished", "secret_rotation_due"} <= set(kinds.KINDS)

    _comment(world, "dana", "@ravi look at this")
    assert _notes_of(world, "ravi")[0]["kind"] == "mention"

    saved = client.put(URL, json={"kinds": {"mention": False, "run_finished": False}}, headers=_as(world, "ravi"))
    assert saved.status_code == 200, saved.text
    off = {k["kind"] for k in saved.json()["kinds"] if not k["enabled"]}
    assert off == {"mention", "run_finished"}
    # Turned-off kinds leave the list, the filter chips and the unread counts for that user only.
    assert "mention" not in [n["kind"] for n in _notes_of(world, "ravi")]
    assert _notes_of(world, "ravi", "mentions") == []
    assert client.get("/api/v1/notifications/counts", headers=_as(world, "ravi")).json()["mentions_unread"] == 0
    _comment(world, "ravi", "@dana noted")
    assert [n["kind"] for n in _notes_of(world, "dana", "mentions")] == ["mention"]
    assert all(k["enabled"] for k in client.get(URL, headers=_as(world, "dana")).json()["kinds"])

    # Turning a kind back on shows what was hidden (nothing was deleted); unlisted kinds keep their setting.
    again = client.put(URL, json={"kinds": {"mention": True}}, headers=_as(world, "ravi")).json()["kinds"]
    assert {k["kind"] for k in again if not k["enabled"]} == {"run_finished"}
    assert "mention" in [n["kind"] for n in _notes_of(world, "ravi")]


def test_settings_validate_kinds_allow_viewers_and_are_audited(world: dict[str, Any]) -> None:
    client = world["client"]
    assert client.put(URL, json={"kinds": {"made_up": False}}, headers=_as(world, "ravi")).status_code == 422
    # A viewer changes only what they see themselves, so the write is allowed.
    assert client.put(URL, json={"kinds": {"run_failed": False}}, headers=_as(world, "vic")).status_code == 200
    assert client.get(URL, headers={"Authorization": "Bearer nope"}).status_code == 401
    logged = client.get(
        "/api/v1/audit/events",
        params={"resource_type": "setting"},
        headers={"Authorization": f"Bearer {world['admin']}"},
    ).json()["items"]
    assert [(e["action"], e["outcome"]) for e in logged] == [
        ("settings_changed", "success"),
        ("settings_changed", "failed"),
    ]


def test_a_deployment_turning_unhealthy_reaches_its_creator_and_the_projects_maintainers(
    world: dict[str, Any],
) -> None:
    portal = world["client"].portal
    assert portal is not None
    dana, ravi, vic = (world["people"][n][0] for n in ("dana", "ravi", "vic"))
    step = {"project_id": world["pid"], "job_id": "dep-1234", "user_id": ravi}
    portal.call(ship.notify_deployment_unhealthy, step, "colours", "Only 1 of 2 replicas are running")
    portal.call(ship.notify_deployment_unhealthy, step, "colours", "Only 1 of 2 replicas are running")  # repeat: no dup

    seen = {
        name: [n for n in _notes_of(world, name) if n["kind"] == "deployment_unhealthy"]
        for name in ("dana", "ravi", "vic")
    }
    assert len(seen["dana"]) == 1 and len(seen["ravi"]) == 1  # the admin and the creator, once each
    assert seen["vic"] == [] and dana != vic
    item = seen["dana"][0]
    assert item["category"] == "alert" and item["severity"] == "error"
    assert item["target"] == {"kind": "deployment", "id": "dep-1234", "label": "colours"}
    assert world["client"].get("/api/v1/notifications/counts", headers=_as(world, "dana")).json()["alerts_unread"] == 1
    # The kind can be turned off by the person.
    world["client"].put(URL, json={"kinds": {"deployment_unhealthy": False}}, headers=_as(world, "dana"))
    assert [n for n in _notes_of(world, "dana") if n["kind"] == "deployment_unhealthy"] == []


class _Deployments:
    async def served_version(self, project_id: str, step: dict[str, Any]) -> tuple[str | None, int | None]:
        return "colours", 1


def _container(name: str, status: str = "running", role: str | None = None) -> dict[str, Any]:
    return {"container": name, "status": status, "role": role}


def test_unhealthy_reasons_and_the_collector_reports_a_transition_once() -> None:
    step = {"job_id": "d1", "project_id": "p", "settings": {"replicas": 2}}
    assert unhealthy_reason(step, [_container("a"), _container("b")], []) is None
    assert unhealthy_reason(step, [_container("a")], []) == "Only 1 of 2 replicas are running"
    assert unhealthy_reason(step, [_container("a", "exited"), _container("b", "exited")], []) == (
        "No replica is running (0 of 2)"
    )
    # A rollout's candidate is not a replica.
    assert unhealthy_reason(step, [_container("a"), _container("c", role="candidate")], []) is not None
    assert "b did not answer" in str(unhealthy_reason(step, [_container("a"), _container("b")], ["b"]))

    told: list[tuple[str, str | None, str]] = []

    async def hook(step_: dict[str, Any], name: str | None, reason: str) -> None:
        told.append((step_["job_id"], name, reason))

    collector = MetricsCollector(_Deployments(), None, None, on_unhealthy=hook)  # type: ignore[arg-type]

    async def scenario() -> None:
        await collector._check_health(step, [_container("a")])
        await collector._check_health(step, [_container("a")])  # still unhealthy: not again
        await collector._check_health(step, [_container("a"), _container("b")])  # recovered
        await collector._check_health(step, [_container("b")])  # unhealthy again: told again

    asyncio.run(scenario())
    assert told == [("d1", "colours", "Only 1 of 2 replicas are running")] * 2


def test_a_sweep_that_ends_by_itself_notifies_whoever_started_it(tmp_path: Path) -> None:
    told: list[tuple[str, str, str]] = []

    async def notify(sweep: dict[str, Any], outcome: str, text: str) -> None:
        told.append((sweep["name"], outcome, text))

    async def scenario() -> None:
        runs, recipes = FakeRuns(), FakeRecipes()
        store = SweepStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
        service = SweepService(store, runs, recipes, poll_seconds=3600, notify=notify)
        ok = await service.create("default", _body(strategy="random", max_trials=1, parallel_trials=1), "u1", "Ada")
        await service.runner(ok["id"]).tick()
        runs.set("run-1", "completed", [0.5, 0.6])
        assert not await service.runner(ok["id"]).tick()
        bad = await service.create("default", _body(strategy="random", parallel_trials=3, name="doomed"), "u1", "Ada")
        await service.runner(bad["id"]).tick()
        for n in (2, 3, 4):
            runs.set(f"run-{n}", "failed", [])
        assert not await service.runner(bad["id"]).tick()
        stopped = await service.create("default", _body(strategy="random", name="halted"), "u1", "Ada")
        await service.control("default", stopped["id"], "stop")
        await service.runner(stopped["id"]).tick()
        await service.shutdown()

    asyncio.run(scenario())
    assert told == [
        ("lr x batch", "completed", "1 of 1 trials completed"),
        ("doomed", "failed", "3 trials failed and none completed"),
    ]  # a sweep the user stops is not announced


def test_the_sweep_item_is_stored_for_its_creator_and_keeps_its_project(world: dict[str, Any]) -> None:
    portal = world["client"].portal
    assert portal is not None
    ravi = world["people"]["ravi"][0]
    sweep = {"id": "sw_1", "name": "lr search", "project_id": world["pid"], "created_by_id": ravi}
    portal.call(training_deps.notify_sweep_ended, sweep, "failed", "its recipe was deleted")
    items = [n for n in _notes_of(world, "ravi") if n["kind"] == "sweep_failed"]
    assert len(items) == 1 and items[0]["title"] == "Sweep lr search failed" and items[0]["severity"] == "error"
    assert items[0]["target"] == {"kind": "sweep", "id": "sw_1", "label": "lr search"}
    assert [n for n in _notes_of(world, "dana") if n["kind"] == "sweep_failed"] == []


class _Job:
    def __init__(self, user_id: str, project_id: str) -> None:
        self.user_id = user_id
        self.metadata = {"project_id": project_id}
        self.config = type("Config", (), {"name": "reviews"})()


def test_a_finished_or_failed_hub_import_notifies_the_person_who_started_it(world: dict[str, Any]) -> None:
    portal = world["client"].portal
    assert portal is not None
    ravi = world["people"]["ravi"][0]
    job = _Job(ravi, world["pid"])
    portal.call(data_jobs._notify_import, job, "imdb", True, "Imported imdb as reviews v1", {"dataset_id": "ds_9"})
    portal.call(data_jobs._notify_import, job, "bad/ref", False, "The dataset has no Parquet files", {})
    found = {n["kind"]: n for n in _notes_of(world, "ravi") if n["kind"].startswith("import_")}
    assert set(found) == {"import_finished", "import_failed"}
    assert found["import_finished"]["target"] == {"kind": "dataset", "id": "ds_9", "label": "reviews"}
    assert found["import_failed"]["severity"] == "error" and found["import_failed"]["target"]["kind"] == "project"
    assert "no Parquet files" in found["import_failed"]["text"]
    assert [n for n in _notes_of(world, "dana") if n["kind"].startswith("import_")] == []
    # A job without a known user or project stores nothing and does not raise.
    portal.call(data_jobs._notify_import, _Job("", world["pid"]), "x", True, "", {})


def test_deliver_logs_instead_of_raising_when_the_store_is_down(caplog: pytest.LogCaptureFixture) -> None:
    store = CollaborationStore("sqlite+aiosqlite:////nonexistent-folder/none.db", migrate=False)

    async def scenario() -> None:
        item = events.sweep_ended({"id": "s", "name": "n"}, True, "x")
        await events.deliver(store, "p", ["u"], item)
        await store.close()

    asyncio.run(scenario())
    assert "Could not store the sweep_failed notification" in caplog.text


def test_import_target_is_the_dataset_only_when_it_finished() -> None:
    done = events.import_ended("imdb", "p", False, "ok", ("ds", "reviews"))
    assert done["target"]["kind"] == "dataset" and done["kind"] == "import_finished"
    failed = events.import_ended("imdb", "p", True, "no", ("ds", "reviews"))
    assert failed["target"] == {"kind": "project", "id": "p", "label": "imdb"} and failed["kind"] == "import_failed"
