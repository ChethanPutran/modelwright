"""Studio and home routes against real stores in a temporary runtime folder: template sizing, code sync, model
import sources, sample projects, automations (with a fake platform and the scheduler's tick) and the onboarding
dismissal."""

from __future__ import annotations

import asyncio
import io
import json
import random
import re
import zipfile
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.routes import automations as automation_routes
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
from backend.core.features.automations import AutomationService, get_automation_store, reset_automation_store, tick
from backend.core.features.samples import (
    SampleProjects,
    data,
    data_galaxies,
    data_grids,
    data_logbooks,
    data_storms,
    data_street,
    data_wildlife,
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
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    for reset in (
        identity.reset_identity_store,
        workspace_store.reset_workspace_store,
        reset_automation_store,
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
    PLATFORM.__init__()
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
        automation_routes.router,
    ):
        app.include_router(router, prefix=API)
    app.dependency_overrides[studio_deps.get_automation_service] = lambda: AutomationService(
        get_automation_store(), PLATFORM
    )
    app.dependency_overrides[studio_deps.get_sample_projects] = lambda: SampleProjects(
        identity.get_identity_store(), datasets, graphs, workspace_store.get_workspace_store()
    )
    with TestClient(app) as test_client:
        yield test_client
    asyncio.run(store.close())
    for reset in (
        identity.reset_identity_store,
        workspace_store.reset_workspace_store,
        reset_automation_store,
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


def test_tour_opens_known_pages_and_names_controls_that_exist(client: TestClient) -> None:
    pages = set(re.findall(r"\{ id: '([^']+)'", (FRONTEND / "navigation" / "sections.js").read_text(encoding="utf-8")))
    steps = _tour_steps(client)
    assert {s["page"] for s in steps if s["page"]} <= pages
    # Buttons of empty screens are named by the backend.
    texts = [f.read_text(encoding="utf-8") for f in FRONTEND.rglob("*.jsx")]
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


def test_guided_galaxies_starts_with_its_pictures_and_a_model_that_paints_their_size(client: TestClient) -> None:
    response = client.post(f"{API}/sample-projects/guided/start", params={"guide_id": "galaxy_painter"})
    assert response.status_code == 201, response.text
    started = response.json()
    headers = {"X-Project-Id": started["project_id"]}
    [dataset] = client.get(f"{API}/datasets", headers=headers).json()
    assert dataset["name"] == "galaxies.zip"
    graph = client.get(f"{API}/model-graphs/{started['graph_id']}", headers=headers).json()
    [definition] = graph["package"]["definitions"].values()
    side = data_galaxies.GALAXY_SIDE
    assert definition["inputs"][0]["type"]["shape"] == ["B", 3, side, side]
    training = started["stages"]["training"]
    assert training["graph_task"] == "flow_matching" and training["model_graph"] == started["graph_id"]
    build_job("training", training, "Training")  # the filled-in form is within the stage's limits


def test_galaxy_pictures_are_deterministic_and_spirals_are_bluer() -> None:
    def pictures() -> dict[str, bytes]:
        archive = zipfile.ZipFile(io.BytesIO(data_galaxies.galaxies_zip()[1]))
        return {name: archive.read(name) for name in archive.namelist()}

    made = pictures()
    assert made == pictures() and len(made) == len(data_galaxies.GALAXY_KINDS) * data_galaxies.GALAXIES_PER_KIND
    rng = np.random.default_rng(0)

    def blueness(kind: str) -> float:
        return mean(float(p[..., 2].mean() - p[..., 0].mean()) for p in (data_galaxies._galaxy(kind, rng) for _ in range(20)))

    assert blueness("spiral") > 0 > blueness("elliptical")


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


@pytest.mark.parametrize("family", ["graph", "vlm"])
def test_captions_train_a_graph_or_a_pretrained_model(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    from backend.core.features.stages.training import TrainingHandler

    response = client.post(f"{API}/sample-projects/guided/start", params={"guide_id": "street_eyes"})
    assert response.status_code == 201, response.text
    training = response.json()["stages"]["training"]
    assert training["program_options"] == "target_field=caption"
    job = build_job("training", {**training, "model_type": family}, "Training")
    taken: list[str] = []

    async def route(name: str) -> dict[str, Any]:
        taken.append(name)
        return {}

    monkeypatch.setattr(TrainingHandler, "_train_graph", lambda self, job, dataset: route("graph"))
    monkeypatch.setattr(TrainingHandler, "_train_vlm", lambda self, job, dataset: route("vlm"))
    asyncio.run(TrainingHandler()._execute(job))
    assert taken == [family]


def test_storm_watch_wires_frames_into_training_and_sizes_the_model_for_two_classes(client: TestClient) -> None:
    from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig

    response = client.post(f"{API}/sample-projects/guided/start", params={"guide_id": "storm_watch"})
    assert response.status_code == 201, response.text
    started = response.json()
    headers = {"X-Project-Id": started["project_id"]}
    graph = client.get(f"{API}/model-graphs/{started['graph_id']}", headers=headers).json()
    [definition] = graph["package"]["definitions"].values()
    frames = FeaturizeConfig.model_validate(started["stages"]["featurize"])
    side = frames.frame_size
    assert definition["inputs"][0]["type"]["shape"] == ["B", 3, frames.frames_per_clip, side, side]
    assert next(n for n in definition["nodes"] if n["id"] == "head")["params"]["out_features"] == 2
    for stage, settings_ in started["stages"].items():
        build_job(stage, settings_, stage)


def test_lights_out_trains_on_every_place_and_its_grids_need_the_links(client: TestClient) -> None:
    response = client.post(f"{API}/sample-projects/guided/start", params={"guide_id": "lights_out"})
    assert response.status_code == 201, response.text
    training = response.json()["stages"]["training"]
    assert training["graph_task"] == "records" and "target_field=light" in training["program_options"]
    build_job("training", training, "Training")

    made = data_grids.grids_jsonl()[1]
    assert made == data_grids.grids_jsonl()[1]
    grids = [json.loads(line) for line in made.decode().splitlines()]
    assert len(grids) == data_grids.GRIDS
    places = [(tuple(row), light) for g in grids for row, light in zip(g["x"], g["light"], strict=True)]
    guess = mean(light == ("dark" if row[data_grids.FIELDS.index("broken")] else "light") for row, light in places)
    assert 0.72 < guess < 0.82  # what a place's own row can tell; the guide says 8 in 10
    distance = [
        max(data_grids.powered(len(g["x"]), g["edges"], {i for i, r in enumerate(g["x"]) if r[0]}, set()).values())
        for g in grids
    ]
    assert mean(d > 3 for d in distance) > 0.5  # beyond what the template's three rounds hear


def test_forest_camera_asks_questions_whose_answers_fit_the_model(client: TestClient) -> None:
    response = client.post(f"{API}/sample-projects/guided/start", params={"guide_id": "forest_camera"})
    assert response.status_code == 201, response.text
    started = response.json()
    build_job("training", started["stages"]["training"], "Training")
    [dataset] = client.get(f"{API}/datasets", headers={"X-Project-Id": started["project_id"]}).json()
    assert dataset["kind"] == "video_text"
    rows = [json.loads(line) for line in (Path(dataset["path"]) / "manifest.jsonl").read_text().splitlines()]
    assert len(rows) == data_wildlife.CLIPS and {r["question"] for r in rows} == set(data_wildlife.QUESTIONS)
    assert max(len(r["question"]) for r in rows) < 32 and max(len(r["caption"]) for r in rows) < 24  # the template's


def test_no_single_radar_picture_tells_a_growing_storm_from_a_fading_one() -> None:
    from backend.core.engines.ml.modalities.video.frames import VIDEO_SUFFIXES

    def rain(image: Any) -> int:
        return int((np.asarray(image)[..., 0] > 100).sum())

    rng = random.Random(1)
    storms = [data_storms.storm_frames(rng) for _ in range(40)]
    assert all(rain(frames[0]) < rain(frames[-1]) for frames in storms)
    # A fading clip is a growing one played backwards; first and last pictures overlap in size between storms.
    assert max(rain(frames[0]) for frames in storms) > min(rain(frames[-1]) for frames in storms)
    made = data_storms.storms_zip()[1]
    assert made == data_storms.storms_zip()[1]
    names = [Path(name) for name in zipfile.ZipFile(io.BytesIO(made)).namelist()]
    assert {name.suffix for name in names} <= VIDEO_SUFFIXES
    assert sorted({name.parent.name for name in names}) == list(data_storms.STORM_CLASSES)
    assert len(names) == 2 * data_storms.STORMS_PER_CLASS


def test_street_pictures_are_named_by_captions_the_model_can_write() -> None:
    made = data_street.street_zip()[1]
    assert made == data_street.street_zip()[1]
    archive = zipfile.ZipFile(io.BytesIO(made))
    rows = [json.loads(line) for line in archive.read("manifest.jsonl").decode().splitlines()]
    assert {row["image"] for row in rows} == set(archive.namelist()) - {"manifest.jsonl"}
    captions = [row["caption"] for row in rows]
    assert len(captions) == data_street.STREET_PICTURES and max(map(len, captions)) < 64  # with the end mark
    assert 0.2 < mean("empty" in caption for caption in captions) < 0.3


def test_a_viewer_may_record_their_own_tour() -> None:
    assert auth.action_for("POST", "/onboarding/tour/complete") == "read"


# --- automations ----------------------------------------------------------------------------------------------------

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


def test_automations_pick_the_deployment_from_a_list(client: TestClient) -> None:
    catalog = client.get(f"{API}/automations/catalog").json()
    specs = [spec for kind in ("triggers", "conditions", "actions") for spec in catalog[kind]]
    fields = [f for spec in specs for f in spec["fields"] if f["key"] == "deployment_id"]
    assert fields and {f["type"] for f in fields} == {"select"}


def test_automation_crud_with_revisions_and_project_isolation(client: TestClient) -> None:
    catalog = client.get(f"{API}/automations/catalog").json()
    assert {t["id"] for t in catalog["triggers"] if not t["disabled"]} == {
        "schedule",
        "run_completed",
        "dataset_change",
        "target_not_met",
        "drift",
        "dependency_changed",
    }
    created = client.post(f"{API}/automations", json=WRITE)
    assert created.status_code == 201, created.text
    automation = created.json()
    assert automation["trigger"]["config_labels"]["cron"].startswith("day at 02:00")
    assert len(automation["next_checks"]) == 3 and automation["actions"][0]["summary"] == "Run pipeline nightly"
    path = f"{API}/automations/{automation['id']}"
    saved = client.put(path, json={**WRITE, "name": "Nightly 2", "base_revision": 1})
    assert saved.status_code == 200 and saved.json()["revision"] == 2
    assert client.put(path, json={**WRITE, "base_revision": 1}).status_code == 409
    paused = client.patch(path, json={"enabled": False}).json()
    assert paused["status"] == "paused" and paused["revision"] == 3  # an open editor follows it (ISS-0463)
    elsewhere = {"X-Project-Id": _other_project(client)}
    assert client.get(path, headers=elsewhere).status_code == 404
    assert client.get(f"{API}/automations", headers=elsewhere).json() == []
    bad = {**WRITE, "trigger": {"type": "webhook", "config": {}}}
    assert client.post(f"{API}/automations", json=bad).status_code == 400
    bad_cron = {**WRITE, "trigger": {"type": "schedule", "config": {"cron": "every day"}}}
    assert client.post(f"{API}/automations", json=bad_cron).status_code == 400
    assert client.delete(path).status_code == 204
    assert client.get(path).status_code == 404


def test_an_automation_must_name_a_pipeline_and_dataset_that_exist(client: TestClient) -> None:
    """ISS-0271: the references are looked up in the project when the automation is saved, not when it fires."""
    ghost = {**WRITE, "actions": [{"type": "run_pipeline", "config": {"pipeline_id": "pl_nope"}}]}
    refused = client.post(f"{API}/automations", json=ghost)
    assert refused.status_code == 400 and "pipeline that does not exist" in refused.json()["detail"]
    assert "pl_nope" in refused.json()["detail"] and client.get(f"{API}/automations").json() == []
    condition = {**WRITE, "conditions": [{"type": "no_active_run", "config": {"pipeline_id": "pl_gone"}}]}
    assert "condition" in client.post(f"{API}/automations", json=condition).json()["detail"]
    trigger = {**WRITE, "trigger": {"type": "dataset_change", "config": {"dataset_id": "ds_nope", "min_new_rows": 5}}}
    assert "dataset that does not exist" in client.post(f"{API}/automations", json=trigger).json()["detail"]

    created = client.post(f"{API}/automations", json=WRITE).json()  # the known pipeline is accepted
    path = f"{API}/automations/{created['id']}"
    stale = client.put(path, json={**ghost, "base_revision": 1})
    assert stale.status_code == 400 and "pl_nope" in stale.json()["detail"]
    assert client.get(path).json()["revision"] == 1


def test_run_now_starts_the_pipeline_and_finishes_after_it(client: TestClient) -> None:
    automation = client.post(f"{API}/automations", json=WRITE).json()
    runs_path = f"{API}/automations/{automation['id']}/runs"
    run = client.post(runs_path)
    assert run.status_code == 202, run.text
    assert run.json()["result"] == "running" and run.json()["execution_id"] == "e1" and run.json()["run_number"] == 7
    skipped = client.post(runs_path).json()  # the first run is still active
    assert skipped["result"] == "skipped"
    engine = AutomationService(get_automation_store(), PLATFORM).engine
    PLATFORM.run_list[0].update(status="completed", ended_at=datetime.now(UTC).isoformat())
    asyncio.run(tick(engine))
    history = client.get(runs_path).json()["items"]
    assert [r["result"] for r in history] == ["skipped", "promoted"]
    assert PLATFORM.promoted == [("e1", "retina")]
    notes = client.get(f"{API}/notifications").json()
    [note] = [n for n in notes["items"] if n["kind"] == "automation_finished"]
    assert note["text"] == "Promoted v2" and note["target"] == {"kind": "run", "id": "e1", "label": "Nightly"}


def test_scheduler_fires_due_schedules_and_finished_runs(client: TestClient) -> None:
    schedule = {**WRITE, "conditions": [], "actions": [{"type": "notify", "config": {}}]}
    automation = client.post(f"{API}/automations", json=schedule).json()
    on_run = {
        **schedule,
        "name": "After a run",
        "trigger": {"type": "run_completed", "config": {"pipeline_id": "pl_1", "outcome": "failed"}},
    }
    second = client.post(f"{API}/automations", json=on_run).json()
    engine = AutomationService(get_automation_store(), PLATFORM).engine
    now = datetime.now(UTC)
    assert asyncio.run(tick(engine, now)) == 0  # nothing due yet
    PLATFORM.run_list.append(
        {
            "execution_id": "e9",
            "pipeline_id": "pl_1",
            "status": "failed",
            "run_number": 9,
            "ended_at": (now + timedelta(minutes=1)).isoformat(),
        }
    )
    assert asyncio.run(tick(engine, now + timedelta(days=1, minutes=1))) == 2
    first_runs = client.get(f"{API}/automations/{automation['id']}/runs").json()["items"]
    assert first_runs[0]["result"] == "succeeded" and first_runs[0]["trigger_summary"].startswith("Scheduled")
    second_runs = client.get(f"{API}/automations/{second['id']}/runs").json()["items"]
    assert second_runs[0]["trigger_summary"] == "Run #9 failed"


def test_sample_zips_do_not_carry_the_time_they_were_made() -> None:
    import io
    import zipfile

    from backend.core.features.samples import data, data_galaxies

    for make_zip in (data.shapes_zip, data.starlight_zip, data_galaxies.galaxies_zip):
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
