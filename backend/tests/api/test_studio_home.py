"""Studio and home routes against real stores in a temporary runtime folder: template sizing, code sync, model
import sources, sample projects and the onboarding dismissal."""

from __future__ import annotations

import asyncio
import io
import json
import random
import re
import zipfile
from collections.abc import Iterator
from pathlib import Path
from statistics import mean
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.routes import datasets as dataset_routes
from backend.api.routes import model_import as import_routes
from backend.api.routes import model_studio as studio_routes
from backend.api.routes import model_studio_authoring as authoring_routes
from backend.api.routes import projects as project_routes
from backend.api.routes import sample_projects as sample_routes
from backend.api.routes import workspace as workspace_routes
from backend.controllers.dataset_controller import DatasetController
from backend.core.engines.datasets.store import DatasetStore
from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.mgir import ModelPackage, content_hash
from backend.core.engines.model_studio.store import ModelGraphStore
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.validator import analyze
from backend.core.features.samples import (
    SampleProjects,
    data,
    data_logbooks,
)
from backend.core.features.workspace import empty_states
from backend.core.features.workspace import store as workspace_store
from backend.core.pipeline.engine.job_builder import build_job
from backend.core.platform.config import settings
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.core.tenancy.preferences import get_preference_store, reset_preference_store
from backend.dependencies import studio as studio_deps

from .test_workspace import ORCHESTRATOR

API = "/api/v1"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    for reset in (
        identity.reset_identity_store,
        workspace_store.reset_workspace_store,
        reset_preference_store,
    ):
        asyncio.run(reset())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "API_TOKENS", "")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    graphs = ModelGraphStore(tmp_path / "graphs")
    datasets = DatasetStore(tmp_path / "uploads", 2**23)
    monkeypatch.setattr(studio_routes._controller, "store", graphs)
    monkeypatch.setattr(studio_routes._controller, "dataset_store", datasets)
    monkeypatch.setattr(dataset_routes, "_controller", DatasetController(datasets))
    from backend.core.pipeline.engine.run_store import RunStore
    from backend.dependencies import controller as controller_deps

    monkeypatch.setattr(controller_deps, "get_orchestrator", lambda: ORCHESTRATOR)
    store = RunStore(settings.RUN_STORE_URL)
    asyncio.run(store.start())
    ORCHESTRATOR.run_store = store
    app = FastAPI()
    app.add_middleware(auth.TokenAuthMiddleware, prefix=API)
    for router in (
        project_routes.router,
        workspace_routes.router,
        dataset_routes.router,
        studio_routes.graphs_router,
        authoring_routes.router,
        import_routes.router,
        sample_routes.router,
    ):
        app.include_router(router, prefix=API)
    app.dependency_overrides[studio_deps.get_sample_projects] = lambda: SampleProjects(
        identity.get_identity_store(), datasets, graphs, workspace_store.get_workspace_store()
    )
    with TestClient(app) as test_client:
        yield test_client
    asyncio.run(store.close())
    for reset in (
        identity.reset_identity_store,
        workspace_store.reset_workspace_store,
        reset_preference_store,
    ):
        asyncio.run(reset())


def _other_project(client: TestClient) -> str:
    response = client.post(f"{API}/projects", json={"name": "Elsewhere"})
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


def _upload(client: TestClient, name: str, content: bytes, project: str | None = None) -> dict[str, Any]:
    headers = {"X-Project-Id": project} if project else {}
    response = client.post(f"{API}/datasets/upload", files={"file": (name, content)}, headers=headers)
    assert response.status_code in (200, 201), response.text
    return dict(response.json())


# --- model studio ---------------------------------------------------------------------------------------------------


def test_template_is_sized_from_the_dataset_and_other_projects_datasets_are_hidden(client: TestClient) -> None:
    rows = "a,b,c,label\n" + "".join(f"{i},{i * 2},{i % 3},{'xyz'[i % 3]}\n" for i in range(30))
    dataset = _upload(client, "rows.csv", rows.encode())
    body = {"dataset_id": dataset["id"], "task_id": "classification", "name": "rows-model"}
    response = client.post(f"{API}/model-studio/templates/small_resnet_cnn/instantiate", json=body)
    assert response.status_code == 200, response.text
    data = response.json()
    head = next(n for n in data["package"]["definitions"]["Model"]["nodes"] if n["id"] == "head")
    assert head["params"]["out_features"] == 3 and data["package"]["name"] == "rows-model"
    assert data["summary"]["parameters"] > 0
    regression = client.post(
        f"{API}/model-studio/templates/mlp_regressor/instantiate",
        json={"dataset_id": dataset["id"], "task_id": "regression"},
    ).json()
    first = regression["package"]["definitions"]["Model"]["nodes"][0]
    assert first["params"]["in_features"] == 3  # a, b, c (label is not numeric)
    other = client.post(
        f"{API}/model-studio/templates/mlp_regressor/instantiate",
        json={"dataset_id": dataset["id"], "task_id": "regression"},
        headers={"X-Project-Id": _other_project(client)},
    )
    assert other.status_code == 404
    assert client.post(f"{API}/model-studio/templates/nope/instantiate", json=body).status_code == 404


def test_code_sync_route_reads_changes_and_refuses_stale_code(client: TestClient) -> None:
    package = get_template("mlp_regressor")["package"]
    parsed = ModelPackage.model_validate(package)
    source = generate(analyze(parsed))["files"]["model.py"]
    body = {
        "package": package,
        "files": {"model.py": source.replace("nn.Linear(64, 1)", "nn.Linear(64, 2)")},
        "base_content_hash": content_hash(parsed),
    }
    response = client.post(f"{API}/model-studio/code-sync", json=body)
    assert response.status_code == 200, response.text
    assert response.json()["changes"][0]["setting"] == "out_features"
    assert client.post(f"{API}/model-studio/code-sync", json={**body, "base_content_hash": "x"}).status_code == 409


def test_import_sources_route_lists_python_files_as_disabled(client: TestClient) -> None:
    sources = {s["id"]: s for s in client.get(f"{API}/model-studio/import-sources").json()}
    assert sources["python_file"]["enabled"] is False
    assert (
        client.post(
            f"{API}/model-studio/imports", json={"analysis_id": "ia_none", "trust_remote_code": False}
        ).status_code
        == 404
    )


# --- sample projects and onboarding ---------------------------------------------------------------------------------


def test_sample_project_creates_project_dataset_graph_and_pipeline(client: TestClient) -> None:
    samples = {s["id"]: s for s in client.get(f"{API}/sample-projects").json()}
    assert {"shapes", "house_prices", "tiny_stories"} <= set(samples) and all(s["available"] for s in samples.values())
    response = client.post(f"{API}/sample-projects/house_prices/instantiate")
    assert response.status_code == 202, response.text
    created = response.json()
    project = created["project"]["id"]
    assert created["project"]["role"] == "admin" and created["job_id"] is None
    headers = {"X-Project-Id": project}
    [dataset] = client.get(f"{API}/datasets", headers=headers).json()
    assert dataset["kind"] == "table"
    [graph] = client.get(f"{API}/model-graphs", headers=headers).json()
    assert graph["name"] == "house_prices-model"
    # The eight feature columns are the model's input; the price (the target) is not one of them
    package = client.get(f"{API}/model-graphs/{graph['id']}", headers=headers).json()["package"]
    assert package["definitions"]["Model"]["inputs"][0]["type"]["shape"] == ["B", 8]
    second = client.post(f"{API}/sample-projects/house_prices/instantiate").json()
    assert second["project"]["name"] == "House prices (sample) 2"
    assert client.post(f"{API}/sample-projects/nope/instantiate").status_code == 404


def test_onboarding_dismissal_is_remembered(client: TestClient) -> None:
    assert client.get(f"{API}/onboarding").json()["dismissed"] is False
    dismissed = client.post(f"{API}/onboarding/dismiss").json()
    assert dismissed["dismissed"] is True and dismissed["dismissed_at"]
    again = client.post(f"{API}/onboarding/dismiss").json()
    assert again["dismissed_at"] == dismissed["dismissed_at"]
    assert client.get(f"{API}/onboarding").json()["dismissed"] is True


def test_tour_completion_is_remembered_apart_from_the_dismissal(client: TestClient) -> None:
    first = client.get(f"{API}/onboarding").json()
    assert first["tour_completed"] is False and first["tour_completed_at"] is None
    done = client.post(f"{API}/onboarding/tour/complete").json()
    assert done["tour_completed"] is True and done["tour_completed_at"]
    assert done["dismissed"] is False
    again = client.post(f"{API}/onboarding/tour/complete").json()
    assert again["tour_completed_at"] == done["tour_completed_at"]


def test_tour_completion_and_notification_choices_keep_each_other(client: TestClient) -> None:
    async def both_orders() -> None:
        store = get_preference_store()
        await store.complete_tour("ada")
        await store.set_disabled_notification_kinds("ada", ["run_failed"])
        assert await store.tour_completed_at("ada") is not None
        await store.set_disabled_notification_kinds("grace", ["run_failed"])
        await store.complete_tour("grace")
        assert await store.disabled_notification_kinds("grace") == ["run_failed"]
        assert await store.tour_completed_at("someone-else") is None

    asyncio.run(both_orders())


FRONTEND = Path(__file__).parents[3] / "frontend" / "src"


def _tour_steps(client: TestClient) -> list[dict[str, Any]]:
    tour = client.get(f"{API}/onboarding/tour").json()
    assert all(tour[k]["title"] and tour[k]["text"] for k in ("welcome", "finish", "finish_without_project"))
    return [step for section in tour["steps"] for step in (section, *section["features"])]


def test_tour_explains_how_to_use_every_sidebar_row(client: TestClient) -> None:
    sidebar = (FRONTEND / "navigation" / "sections.js").read_text(encoding="utf-8")
    sidebar = sidebar.split("export const SECTIONS")[1].split("];")[0]
    expected = {
        block.split("'")[0]: re.findall(r"\{ id: '([^']+)', label: '([^']+)'", block)
        for block in sidebar.split("\n    id: '")[1:]
    }
    steps = {s["target"]: s["features"] for s in client.get(f"{API}/onboarding/tour").json()["steps"]}
    rows = {k: [(f["target"], f["title"]) for f in steps[k] if f["page"] == f["target"]] for k in expected}
    assert expected and rows == expected
    assert all(f["how"] for k in expected for f in steps[k])


def test_the_tour_shows_compute_and_settings_to_platform_admins_only(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.tenancy.identity import auth

    token = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", auth.hash_token(token))
    admin = {"Authorization": f"Bearer {token}"}
    store = identity.get_identity_store()
    dev = asyncio.run(store.create_user("Dev", "developer"))
    dev_token, _ = asyncio.run(store.create_token(dev["id"], "t"))

    def tools(headers: dict[str, str]) -> list[str]:
        steps = client.get(f"{API}/onboarding/tour", headers=headers).json()["steps"]
        return [f["target"] for f in next(s for s in steps if s["target"] == "tools")["features"]]

    assert {"compute", "settings"} <= set(tools(admin))
    member = tools({"Authorization": f"Bearer {dev_token}"})
    assert "compute" not in member and "settings" not in member and "search" in member


def test_tour_opens_known_pages_and_names_controls_that_exist(client: TestClient) -> None:
    pages = set(re.findall(r"\{ id: '([^']+)'", (FRONTEND / "navigation" / "sections.js").read_text(encoding="utf-8")))
    steps = _tour_steps(client)
    assert {s["page"] for s in steps if s["page"]} <= pages
    # Buttons of empty screens are named by the backend.
    texts = [f.read_text(encoding="utf-8") for f in FRONTEND.rglob("*") if f.suffix in {".js", ".jsx"}]
    texts.append(json.dumps(empty_states.__dict__, default=str))
    source = "\n".join(texts)
    for guide in client.get(f"{API}/onboarding/tour").json()["guided_projects"]:
        assert {s["page"] for s in guide["steps"]} <= pages
        steps += guide["steps"]
    # Named by the backend, or put together from a number.
    elsewhere = {"Search Hugging Face Hub", "Epochs", "Preview 200 rows", "Promote v1"}
    controls = {c for s in steps for h in s["how"] for c in h["controls"]} - elsewhere
    assert controls and [c for c in sorted(controls) if c not in source] == []


def test_guided_project_prepares_data_and_model_but_no_pipeline(client: TestClient) -> None:
    guide = client.get(f"{API}/onboarding/tour").json()["guided_project"]
    response = client.post(f"{API}/sample-projects/guided/start")
    assert response.status_code == 201, response.text
    started = response.json()
    headers = {"X-Project-Id": started["project_id"]}
    [dataset] = client.get(f"{API}/datasets", headers=headers).json()
    [graph] = client.get(f"{API}/model-graphs", headers=headers).json()
    assert graph["id"] == started["graph_id"]
    training = started["stages"]["training"]
    assert (training["model_graph"], training["dataset_path"]) == (graph["id"], dataset["path"])
    # Every stage a step offers has its settings, and the user has to add it before going on.
    offered = {s["stage"]: s["done_when"] for s in guide["steps"] if s["stage"]}
    assert offered == {stage: f"{stage}_added" for stage in started["stages"]}
    again = client.post(f"{API}/sample-projects/guided/start").json()
    assert again["project_id"] != started["project_id"]


def test_a_guided_project_that_cannot_be_filled_is_removed(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    before = {p["id"] for p in client.get(f"{API}/projects").json()}

    def fail(*_: Any) -> None:
        raise ValueError("no graph")

    monkeypatch.setattr(SampleProjects, "_graph", fail)
    assert client.post(f"{API}/sample-projects/guided/start").status_code == 400
    assert {p["id"] for p in client.get(f"{API}/projects").json()} == before


def test_guided_wells_leaves_the_import_to_the_user_and_sizes_the_model_for_it(client: TestClient) -> None:
    [guide] = [g for g in client.get(f"{API}/onboarding/tour").json()["guided_projects"] if g["id"] == "safe_wells"]
    response = client.post(f"{API}/sample-projects/guided/start", params={"guide_id": "safe_wells"})
    assert response.status_code == 201, response.text
    started = response.json()
    headers = {"X-Project-Id": started["project_id"]}
    assert client.get(f"{API}/datasets", headers=headers).json() == []
    graph = client.get(f"{API}/model-graphs/{started['graph_id']}", headers=headers).json()
    [definition] = graph["package"]["definitions"].values()
    assert definition["inputs"][0]["type"]["shape"] == ["B", len(data.WELL_READINGS)]
    # What the user makes later is named in braces for the UI to fill in; every step's button has its material.
    assert started["stages"]["training"] | {"recipe": "{recipe}", "dataset_path": "{clean_dataset}"} == (
        started["stages"]["training"]
    )
    assert all(started["materials"].values())
    assert len(started["materials"]["request"]["inputs"]) >= 50, "monitoring measures no drift on fewer inputs"
    assert {s["stage"] for s in guide["steps"] if s["stage"]} == set(started["stages"])
    file = client.get(f"{API}/sample-projects/guided/safe_wells/data")
    assert file.content == data.wells_csv()[1] and 'filename="wells.csv"' in file.headers["content-disposition"]


def test_an_unknown_guide_and_one_without_a_file_are_not_found(client: TestClient) -> None:
    assert client.post(f"{API}/sample-projects/guided/start", params={"guide_id": "nope"}).status_code == 404
    assert client.get(f"{API}/sample-projects/guided/nope/data").status_code == 404
    assert client.get(f"{API}/sample-projects/guided/hidden_planets/data").status_code == 404


def test_well_data_is_deterministic_and_as_messy_as_the_guide_says() -> None:
    _, content = data.wells_csv()
    assert content == data.wells_csv()[1]
    header, *rows = content.decode().splitlines()
    assert header.split(",") == ["village", *data.WELL_READINGS, "water"]
    assert len(set(rows)) < len(rows), "some wells are entered twice"
    assert any("" in row.split(",") for row in rows), "some readings are missing"
    unsafe = mean(row.endswith(",unsafe") for row in rows)
    assert 0.4 < unsafe < 0.6, "the guide says about half"


def test_starlight_data_is_deterministic_and_only_planets_dip() -> None:
    def pictures() -> dict[str, bytes]:
        archive = zipfile.ZipFile(io.BytesIO(data.starlight_zip()[1]))
        return {name: archive.read(name) for name in archive.namelist()}

    assert pictures() == pictures() and len(pictures()) == len(data.STAR_CLASSES) * data.STARS_PER_CLASS

    def deepest_dip(planet: bool, seed: int) -> float:
        return -min(data._brightness(random.Random(seed), planet))

    dips = [mean(deepest_dip(planet, seed) for seed in range(50)) for planet in (True, False)]
    assert dips[0] > 2 * dips[1]


def test_guided_logbooks_start_with_forms_within_the_stages_limits(client: TestClient) -> None:
    response = client.post(f"{API}/sample-projects/guided/start", params={"guide_id": "ships_log"})
    assert response.status_code == 201, response.text
    started = response.json()
    headers = {"X-Project-Id": started["project_id"]}
    [dataset] = client.get(f"{API}/datasets", headers=headers).json()
    assert dataset["name"] == "ships_log.jsonl"
    training = started["stages"]["training"]
    assert training["graph_task"] == "seq2seq" and training["model_graph"] == started["graph_id"]
    build_job("training", training, "Training")
    assert started["stages"]["evaluation"]["dataset_path"] == training["dataset_path"]


def test_logbook_entries_fit_the_model_and_agree_with_their_records() -> None:
    name, content = data_logbooks.logbook_jsonl()
    assert (name, content) == data_logbooks.logbook_jsonl()
    rows = [json.loads(line) for line in content.decode().splitlines()]
    assert len(rows) == data_logbooks.LOG_ENTRIES
    for row in rows:
        assert max(len(row["source"].encode()), len(row["target"].encode())) < 64  # the template's length, end mark included
        day, wind, force, bar, sky = (part.split("=")[-1] for part in row["target"].split(" "))
        entry = row["source"].lower()
        assert day[:4] in entry and bar in entry and sky in entry
        assert data_logbooks.WINDS[int(force)] in entry and (wind == "-") == (force == "0")


def test_a_viewer_may_record_their_own_tour() -> None:
    assert auth.action_for("POST", "/onboarding/tour/complete") == "read"


def test_sample_zips_do_not_carry_the_time_they_were_made() -> None:
    import io
    import zipfile

    from backend.core.features.samples import data

    for make_zip in (data.shapes_zip, data.starlight_zip):
        with zipfile.ZipFile(io.BytesIO(make_zip()[1])) as archive:
            assert {entry.date_time for entry in archive.infolist()} == {(1980, 1, 1, 0, 0, 0)}


@pytest.mark.parametrize("sample_id", ["shapes", "house_prices", "tiny_stories"])
def test_every_sample_generates_data_and_a_valid_pipeline(sample_id: str, tmp_path: Path) -> None:
    from backend.core.features.samples.catalog import sample
    from backend.core.features.samples.service import pipeline_document
    from backend.core.features.workspace import definitions

    s = sample(sample_id)
    name, content = s.generate()
    assert content == s.generate()[1]  # deterministic
    writer = DatasetStore(tmp_path / "uploads", 2**22).writer(name, "p1")
    writer.write(content)
    meta = writer.finish()
    assert meta["kind"] == {"shapes": "image_folder", "house_prices": "table", "tiny_stories": "text"}[sample_id]
    document = pipeline_document(s, meta["path"], "mg_1" if s.graph_template else None)
    definitions.check_document(document, definitions.stage_ids())
    assert not {n["type"] for n in document["nodes"]} & set(s.skip)
    assert meta["path"] in str(document)
