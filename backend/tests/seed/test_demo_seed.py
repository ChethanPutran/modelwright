"""The demo seed fills every area through the real stores and API, only once, and cleans up after a failure.

The fixture runs the whole seed once (the app's lifespan, real CPU training runs of the tiny shapes model: about a
minute); the tests read the result back through the API like the screens do.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.core.features.automations import AUTOMATIONS
from backend.core.features.labeling import LABELING
from backend.core.features.training.recipes import validate_settings
from backend.core.platform.features import FEATURES
from backend.dependencies import controller
from backend.main import app
from backend.seed import extras, runner, startup
from backend.seed.context import MODEL_NAME


def _forget_orchestrator() -> None:
    """The orchestrator keeps Redis connections of the event loop it ran on; each app start here has its own loop."""
    controller._orchestrator = None


def _seed() -> runner.SeedReport:
    _forget_orchestrator()
    return asyncio.run(runner.seed_demo())


@pytest.fixture(scope="module")
def seeded() -> runner.SeedReport:
    # An earlier test may leave a store cached on its own (now deleted) database, e.g. one whose app has no lifespan.
    # Starting and stopping the app drops every cached store, so the seed and the reads below use the same database.
    _forget_orchestrator()
    with TestClient(app):
        pass
    return _seed()


@pytest.fixture(scope="module")
def api(seeded: runner.SeedReport) -> Iterator[Any]:
    """GET as the demo project. The seed stopped the app it started, so this client starts the app again (lifespan);
    it is first used after the second-run test, so two lifespans never overlap."""
    headers = {"X-Project-Id": seeded.project_id}
    _forget_orchestrator()
    with TestClient(app) as client:

        def get(path: str) -> Any:
            response = client.get(f"/api/v1{path}", headers=headers)
            assert response.status_code == 200, (path, response.text[:300])
            return response.json()

        yield get


def _items(body: Any) -> list[Any]:
    if isinstance(body, list):
        return body
    for key in ("items", "executions", "jobs"):
        if isinstance(body.get(key), list):
            return list(body[key])
    raise AssertionError(f"no list in {list(body)}")


def test_the_first_run_makes_every_area(seeded: runner.SeedReport) -> None:
    assert not seeded.already_seeded
    created = seeded.created
    assert created["projects"] == 1 and created["sweep_trials"] == 18
    # The labeling task needs the Labeling plugin; the demo is made without one when it is not installed.
    assert created.get("annotations", 0) == (8 if LABELING in FEATURES else 0)
    assert (created["runs_completed"], created["runs_failed"], created["runs_stopped"]) == (4, 1, 1)
    assert (
        created["model_versions"] == 7
        and created["registered_models"] == 4
        and created["graph_comments"] == 1
        and created["exports"] == 1
    )
    assert created.get("automation_runs", 0) == (1 if AUTOMATIONS in FEATURES else 0)  # the same for automations
    for area in ("members", "invites", "tokens", "secrets", "custom_components", "data_pipelines", "bundle_exports"):
        assert created[area] > 0, area


def test_a_second_run_changes_nothing(seeded: runner.SeedReport) -> None:
    again = _seed()
    assert again.already_seeded and again.project_id == seeded.project_id and not again.created


def test_a_demo_missing_the_extra_rows_is_topped_up(seeded: runner.SeedReport) -> None:
    from backend.core.features.automations.store import get_automation_store
    from backend.core.features.registry.store import get_registry_store

    async def remove() -> None:
        automations, registry = get_automation_store(), get_registry_store()
        for found in await automations.list_automations(seeded.project_id):
            if found["name"] == extras.EXTRA_AUTOMATIONS[1]["name"]:
                await automations.delete(seeded.project_id, found["id"])
        await registry.delete_model(seeded.project_id, "shapes-small")

    asyncio.run(remove())
    topped = _seed()
    assert topped.already_seeded and topped.created == {
        **({"automations": 1} if AUTOMATIONS in FEATURES else {}),
        "registered_models": 1,
        "model_versions": 1,
    }
    assert not _seed().created  # and the next run is a no-op again


def test_runs_are_real_and_include_a_failed_and_a_stopped_one(api: Any) -> None:
    runs = _items(api("/pipelines/executions?limit=50"))
    statuses = [r["status"] for r in runs]
    assert statuses.count("failed") == 1 and statuses.count("cancelled") == 1
    assert statuses.count("completed") >= (6 if AUTOMATIONS in FEATURES else 5)
    # 4 training runs, the export, the data build and, with the Automations plugin, the automation's run
    failed = next(r for r in runs if r["status"] == "failed")
    analysis = api(f"/pipelines/executions/{failed['execution_id']}/failure")
    assert "two class folders" in str(analysis)
    stopped = next(r for r in runs if r["status"] == "cancelled")
    checkpoints = api(f"/pipelines/executions/{stopped['execution_id']}/checkpoints")
    assert len(checkpoints["items"]) == 1  # the stopped graph trainer kept its checkpoint


def test_models_evaluations_batch_jobs_and_overview(api: Any, seeded: runner.SeedReport) -> None:
    model = api(f"/models/{MODEL_NAME}")
    assert len(model["versions"]) == 4
    assert {m["name"] for m in api("/models")} == {MODEL_NAME, "shapes-small", "shapes-baseline", "shapes-int8"}
    assert api(f"/models/{MODEL_NAME}/versions/1/card")["sections"]["licence"]
    assert len(_items(api("/evaluation/reports?limit=50"))) >= 4
    assert [j["status"] for j in _items(api("/batch-inference/jobs?limit=50"))] == ["completed"]
    overview = api(f"/projects/{seeded.project_id}/overview")
    assert overview["production_model"]["model_version"]["version"] == 1
    assert overview["models"] == {"registered": 4, "in_production": 1}
    assert api("/pipelines/artifacts?kind=model_path")["artifacts"]


def test_people_studio_and_data_areas(api: Any) -> None:
    assert len(api("/secrets")) == 3
    assert {i["email"] for i in api("/auth/invites")} == {"new.member@example.com"}
    assert len(api("/model-studio/custom-components")) == 1
    # The Shapes sample brings its own data pipeline; the demo adds one that also augments, and builds it.
    assert {p["name"] for p in api("/data-pipelines")} == {"Shapes: clean", "Shapes: clean and split"}
    assert len(api("/datasets")) == 2
    if AUTOMATIONS in FEATURES:
        automations = api("/automations")
        assert len(automations) == 3 and not any(a["enabled"] for a in automations)
        automation = next(a for a in automations if a["name"].startswith("Nightly"))
        assert automation["enabled"] is False  # run once by hand; the scheduler never fires it
        assert api(f"/automations/{automation['id']}")["run_as"] == "project automation account"  # not the user's id
        assert len(_items(api(f"/automations/{automation['id']}/runs"))) == 1
    (sweep,) = api("/sweeps")
    recipe = api(f"/recipes/{sweep['recipe_id']}")
    # Train Best runs the recipe with the best trial's settings, so they must be valid for it (ISS-0462)
    assert set(sweep["best"]["params"]) == {"learning_rate", "batch_size"}
    assert validate_settings({**recipe["settings"], **sweep["best"]["params"]})
    # The sweep's recipe, and one per saved Training step whose own settings moved into a recipe (ISS-0490): the long
    # run, the full run and the two demo runs that change the defaults.
    names = sorted(r["name"] for r in api("/recipes"))
    assert len(names) == 5 and sum(n.endswith(" · Training") for n in names) == 4, names
    assert _items(api("/audit/events?limit=50"))


def test_first_start_seeding_is_off_by_default_and_skips_a_used_database(seeded: runner.SeedReport) -> None:
    from backend.core.platform.config import settings

    assert settings.SEED_DEMO_ON_FIRST_START is False
    assert asyncio.run(startup.database_is_empty()) is False  # the demo project exists now
