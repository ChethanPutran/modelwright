"""Training recipes (d21 "TrainingRecipe"): saved settings with revisions, the editor form, and Run."""

from __future__ import annotations

import io
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient

from backend.api.routes import datasets as dataset_routes
from backend.api.routes import recipes as recipe_routes
from backend.controllers import recipe_controller
from backend.controllers.dataset_controller import DatasetController
from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.training import recipes
from backend.core.features.training.recipes import RecipeStore
from backend.dependencies import controller as controller_deps

EXECUTION = "11111111-2222-3333-4444-555555555555"


class RecordingOrchestrator:
    """Records the pipelines it is asked to run."""

    def __init__(self) -> None:
        self.pipelines: list[tuple[Any, str]] = []
        self.origins: list[dict[str, Any] | None] = []

    async def _execute_pipeline(
        self,
        pipeline: Any,
        user_id: Any,
        priority: Any,
        project_id: str,
        pipeline_id: str | None = None,
        **_run_info: Any,
    ) -> dict[str, Any]:
        self.pipelines.append((pipeline, project_id))
        self.origins.append(_run_info.get("origin"))
        return {"execution_id": EXECUTION, "pipeline_id": pipeline.id, "status": "started"}


@pytest.fixture
def orchestrator(monkeypatch: pytest.MonkeyPatch) -> RecordingOrchestrator:
    fake = RecordingOrchestrator()
    monkeypatch.setattr(controller_deps, "get_orchestrator", lambda: fake)
    return fake


@pytest.fixture
def client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, orchestrator: RecordingOrchestrator
) -> Iterator[TestClient]:
    monkeypatch.setattr(
        recipe_controller, "_controller", recipe_controller.RecipeController(RecipeStore(tmp_path / "r"))
    )
    monkeypatch.setattr(dataset_routes, "_controller", DatasetController(DatasetStore(tmp_path / "uploads", 2**20)))
    app = FastAPI()

    @app.middleware("http")
    async def project_header(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.project_id = request.headers.get("X-Project-Id") or "default"
        return await call_next(request)

    app.include_router(dataset_routes.router, prefix="/api/v1")
    app.include_router(recipe_routes.router, prefix="/api/v1")
    with TestClient(app) as test_client:
        yield test_client


def _dataset(client: TestClient, project: str = "default") -> str:
    upload = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("corpus.jsonl", io.BytesIO(b'{"text": "a"}\n'), "application/json")},
        headers={"X-Project-Id": project},
    )
    return str(upload.json()["id"])


def _create(client: TestClient, **body: Any) -> Any:
    return client.post("/api/v1/recipes", json={"name": "small gpt", **body})


def test_a_recipe_is_saved_with_revisions_yaml_and_its_dataset(client: TestClient) -> None:
    dataset_id = _dataset(client)
    created = _create(client, settings={"learning_rate": 0.001, "num_epochs": 2}, dataset_id=dataset_id)
    assert created.status_code == 201
    recipe = created.json()
    assert recipe["revision"] == 1 and recipe["dataset_name"] == "corpus.jsonl" and recipe["dataset_version"] == "v1"
    assert "learning_rate: 0.001" in recipe["yaml"] and recipe["edits_since_last_run"] == 1
    path = f"/api/v1/recipes/{recipe['id']}"

    same = client.put(path, json={"name": "renamed", "dataset_id": dataset_id}).json()
    assert same["revision"] == 1 and same["name"] == "renamed" and same["settings"] == recipe["settings"]
    edited = client.put(path, json={"name": "renamed", "dataset_id": dataset_id, "yaml": "learning_rate: 0.002\n"})
    assert edited.json()["revision"] == 2 and edited.json()["settings"] == {"learning_rate": 0.002}
    assert edited.json()["sha256"] != recipe["sha256"]
    listed = client.get("/api/v1/recipes").json()
    assert [r["id"] for r in listed] == [recipe["id"]] and listed[0][
        "dataset_name"
    ] == "corpus.jsonl"  # names, ISS-0258


def test_a_recipe_holds_settings_for_other_stages_and_the_editor_lists_their_fields(client: TestClient) -> None:
    dataset_id = _dataset(client)
    created = _create(
        client, settings={"num_epochs": 2}, dataset_id=dataset_id, stages={"preprocessing": {"validation_split": 0.1}}
    )
    assert created.status_code == 201, created.text
    recipe = created.json()
    assert recipe["stages"] == {"preprocessing": {"validation_split": 0.1}}
    path = f"/api/v1/recipes/{recipe['id']}"
    kept = client.put(path, json={"name": "x", "dataset_id": dataset_id, "settings": {"num_epochs": 2}}).json()
    assert kept["stages"] == recipe["stages"] and kept["revision"] == 1  # a write without stages keeps them
    changed = client.put(
        path, json={"name": "x", "dataset_id": dataset_id, "stages": {"preprocessing": {"validation_split": 0.2}}}
    ).json()
    assert changed["revision"] == 2 and changed["stages"]["preprocessing"]["validation_split"] == 0.2
    bad = client.put(
        path, json={"name": "x", "dataset_id": dataset_id, "stages": {"preprocessing": {"validation_split": 5}}}
    )
    assert bad.status_code == 400 and "outside" in bad.text
    form = client.get("/api/v1/recipes/stage-forms/preprocessing").json()
    assert "validation_split" in {f["key"] for f in form[0]["fields"]}
    assert client.get("/api/v1/recipes/stage-forms/nostage").status_code == 400


def test_bad_settings_yaml_and_bindings_are_refused(client: TestClient) -> None:
    assert _create(client, settings={"no_such_setting": 1}).status_code == 400
    assert _create(client, settings={"learning_rate": "fast"}).status_code == 400
    assert _create(client, yaml="- a list").status_code == 400
    assert _create(client, settings={}, yaml="seed: 1").status_code == 400
    assert _create(client, dataset_id="0123456789ab").status_code == 400
    other = _dataset(client, project="p_other")
    assert _create(client, dataset_id=other).status_code == 400
    assert _create(client, model_graph_id="mg_000000000000").status_code == 400


def test_recipes_stay_in_their_project(client: TestClient) -> None:
    recipe = _create(client).json()
    other = {"X-Project-Id": "p_other"}
    assert client.get(f"/api/v1/recipes/{recipe['id']}", headers=other).status_code == 404
    assert client.get("/api/v1/recipes", headers=other).json() == []
    assert client.put(f"/api/v1/recipes/{recipe['id']}", json={"name": "x"}, headers=other).status_code == 404
    assert client.get("/api/v1/recipes/rc_nothere12345").status_code == 404


def test_the_form_has_the_catalog_fields_that_apply_to_the_model_family(client: TestClient) -> None:
    lm = _create(client, settings={"model_type": "gpt"}).json()
    keys = {f["key"] for s in client.get(f"/api/v1/recipes/{lm['id']}/form").json() for f in s["fields"]}
    assert {"learning_rate", "optimizer", "mixed_precision", "n_layer"} <= keys
    assert not keys & {"dataset_path", "model_graph", "model_name", "validation_split"}
    graph = _create(client, settings={"model_type": "graph"}).json()
    form = client.get(f"/api/v1/recipes/{graph['id']}/form").json()
    keys = {f["key"] for s in form for f in s["fields"]}
    assert {"validation_split", "mixed_precision", "ema_decay"} <= keys and "warmup_ratio" not in keys
    optimizer = next(f for s in form for f in s["fields"] if f["key"] == "optimizer")
    assert optimizer["control"] == "select" and {o["value"] for o in optimizer["options"]} >= {"adamw", "sgd"}


def test_run_starts_a_training_pipeline_and_records_the_run(
    client: TestClient, orchestrator: RecordingOrchestrator
) -> None:
    unbound = _create(client).json()
    assert client.post(f"/api/v1/recipes/{unbound['id']}/run", json={"evaluate": True}).status_code == 400
    dataset_id = _dataset(client)
    recipe = _create(client, settings={"num_epochs": 2}, dataset_id=dataset_id, model_name="distilgpt2").json()
    path = f"/api/v1/recipes/{recipe['id']}"
    targeted = client.post(f"{path}/run", json={"evaluate": False, "compute_target_id": "gpu-box"})
    assert targeted.status_code == 400

    started = client.post(f"{path}/run", json={"evaluate": True})
    assert started.status_code == 202 and started.json() == {"execution_id": EXECUTION}
    pipeline, project = orchestrator.pipelines[-1]
    assert project == "default" and set(pipeline.nodes) == {"train", "evaluate"}
    train = pipeline.nodes["train"].config.parameters
    assert (
        train["num_epochs"] == 2
        and train["model_name"] == "distilgpt2"
        and train["dataset_path"].endswith("corpus.jsonl")
    )
    # The run records which recipe revision configured it (D22 §5).
    expected = {"id": recipe["id"], "revision": recipe["revision"], "requested": "latest"}
    assert orchestrator.origins[-1] == {"recipe": expected}
    after = client.get(path).json()
    assert after["last_execution_id"] == EXECUTION and after["edits_since_last_run"] == 0
    origin = recipe_controller.get_recipe_controller().store.origin_of(EXECUTION, "default")
    assert origin == {"kind": "recipe", "recipe_id": recipe["id"]}
    assert recipe_controller.get_recipe_controller().store.origin_of(EXECUTION, "p_other") is None


def test_estimate_counts_parameters_memory_and_fits_without_running(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.pipeline.compute import service as compute_service

    async def machines(_: Any) -> list[dict[str, Any]]:
        return [
            {"id": "big", "name": "big", "hardware": {"gpus": [{"name": "A100", "memory_gb": 40}], "memory_gb": 128}},
            {"id": "tiny", "name": "tiny", "hardware": {"gpus": [{"name": "GT", "memory_gb": 1.0}], "memory_gb": 8}},
        ]

    monkeypatch.setattr(compute_service, "machines", machines)
    model = tmp_path / "gpt"
    model.mkdir()
    (model / "config.json").write_text('{"n_layer": 4, "n_embd": 256, "vocab_size": 5000, "n_positions": 256}')
    settings = {"model_type": "gpt", "batch_size": 32, "max_length": 256}
    created = _create(client, settings=settings, model_name=str(model))
    assert created.status_code == 201, created.text
    recipe = created.json()
    path = f"/api/v1/recipes/{recipe['id']}/estimate"
    estimate = client.post(path, json={"settings": None}).json()
    params = 4 * (12 * 256 * 256 + 13 * 256) + 5000 * 256 + 256 * 256 + 2 * 256
    assert estimate["basis"] == "formula" and estimate["parameters"] == {"total": params, "trainable": params}
    parts = estimate["memory_breakdown_gb"]
    assert parts["optimizer"] == pytest.approx(2 * parts["weights"], abs=0.001)  # AdamW: two fp32 moments
    assert estimate["peak_memory_gb"] == pytest.approx(sum(parts.values()), abs=0.01)
    assert estimate["effective_batch"] == 32 and estimate["memory_label"] == "VRAM"
    assert estimate["total_steps"] is None and estimate["lr_schedule"] == []  # LM steps depend on tokenizing
    assert estimate["minutes_per_run"] is None and estimate["cost"] is None and estimate["throughput"] is None
    verdicts = {f["compute_target_id"]: f["verdict"] for f in estimate["fits"]}
    assert verdicts["big"] == "fits" and verdicts["tiny"] in ("fits_with_changes", "does_not_fit")
    assert all(set(s["settings_patch"]) == {"batch_size"} for s in estimate["suggestions"])
    smaller = client.post(path, json={"settings": {"batch_size": 4}}).json()
    assert smaller["memory_breakdown_gb"]["activations"] < parts["activations"]
    assert client.post(path, json={"settings": {"batch_size": "big"}}).status_code == 400
    assert client.post(path, json={}, headers={"X-Project-Id": "p_other"}).status_code == 404
    unknown = _create(client, settings={"model_type": "gpt"}, model_name="org/not-cached-anywhere").json()
    blank = client.post(f"/api/v1/recipes/{unknown['id']}/estimate", json={}).json()
    assert blank["parameters"] is None and blank["peak_memory_gb"] is None and blank["fits"] == []


def test_estimate_formulas_for_graph_steps_and_the_learning_rate_curve() -> None:
    from backend.core.features.training import estimate

    graph = {"validation_split": 0.2, "batch_size": 10, "num_epochs": 3, "max_steps": 0}
    assert estimate.graph_total_steps(graph, 100) == 24  # 80 training rows / 10 = 8 batches x 3 epochs
    assert estimate.graph_total_steps({**graph, "max_steps": 5}, 100) == 5
    assert estimate.graph_total_steps(graph, None) is None
    lm = {"learning_rate": 0.01, "scheduler": "cosine", "warmup_ratio": 0.1}
    curve = estimate.lr_schedule(lm, 100, is_graph=False)
    assert curve[0] == [0, 0.0] and curve[-1] == [100, 0.0] and len(curve) <= estimate.LR_POINTS
    assert max(lr for _, lr in curve) == pytest.approx(0.01, rel=0.05)
    assert estimate.lr_schedule({**lm, "scheduler": "constant"}, 10, is_graph=True)[-1] == [10, 0.01]
    size = estimate.graph_size({"summary": {"parameters": 1000, "activation_bytes": 4000, "batch_example": 2}})
    assert size is not None and size.activation_bytes_per_sample == 2000


def test_a_recipe_is_deleted_only_in_its_own_project(client: TestClient) -> None:
    recipe = _create(client).json()
    other = {"X-Project-Id": "p_other"}
    assert client.delete(f"/api/v1/recipes/{recipe['id']}", headers=other).status_code == 404
    assert client.delete(f"/api/v1/recipes/{recipe['id']}").status_code == 204
    assert client.get(f"/api/v1/recipes/{recipe['id']}").status_code == 404
    assert client.get("/api/v1/recipes").json() == []
    assert client.delete(f"/api/v1/recipes/{recipe['id']}").status_code == 404


def test_a_recipe_bound_to_a_graph_trains_the_graph_unless_it_names_another_family(tmp_path: Path) -> None:
    """ISS-0250: a graph-bound recipe with default settings ran as a text model and failed with 'No data files'."""
    controller = recipe_controller.RecipeController(RecipeStore(tmp_path / "r"))
    record = {"id": "rc_1", "name": "g", "revision": 1, "model_graph_id": "mg_1", "settings": {"num_epochs": 2}}
    config = controller.pipeline_json(record, evaluate=False)["nodes"][0]["config"]
    assert config["model_type"] == "graph" and config["model_graph"] == "mg_1"
    chosen = controller.pipeline_json({**record, "settings": {"model_type": "gpt"}}, evaluate=False)["nodes"][0]
    assert chosen["config"]["model_type"] == "gpt"


def test_a_blank_or_overlong_name_is_refused(client: TestClient) -> None:
    """ISS-0251: recipes (and sweeps) were created with an empty or whitespace name."""
    assert _create(client, name="").status_code == 422
    assert _create(client, name="   ").status_code == 422
    assert _create(client, name="x" * 201).status_code == 422
    assert _create(client, name="  padded  ").json()["name"] == "padded"


def test_a_sweep_needs_a_name() -> None:
    from pydantic import ValidationError

    from backend.api.schemas.sweeps import SweepCreate

    SweepCreate.model_validate(SweepCreate.EXAMPLE)
    with pytest.raises(ValidationError):
        SweepCreate.model_validate({**SweepCreate.EXAMPLE, "name": "  "})


def test_two_people_saving_one_recipe_at_once_do_not_collide(tmp_path: Path) -> None:
    """ISS-0255: concurrent saves shared one temp file and one read-modify-write; one of them failed with a 500."""
    import threading

    store = RecipeStore(tmp_path / "r")
    record = store.create("shared", {"learning_rate": 0.001}, {}, "default")
    failures: list[Exception] = []

    def edit(i: int) -> None:
        try:
            for n in range(10):
                store.save(record["id"], "default", f"editor {i}", {"learning_rate": 0.001 * (i * 10 + n + 2)}, {})
                store.add_run(record["id"], "default", f"run-{i}-{n}")
        except Exception as exc:
            failures.append(exc)

    threads = [threading.Thread(target=edit, args=(i,)) for i in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert failures == []
    final = store.get(record["id"], "default")
    assert final["revision"] == 61 and len(final["runs"]) == 60


def test_a_step_cap_that_ends_training_before_the_epochs_is_pointed_out() -> None:
    from backend.core.features.training.estimate import step_cap_suggestion

    settings = {"max_steps": 200, "num_epochs": 20, "batch_size": 16, "validation_split": 0.2}
    patch = step_cap_suggestion(settings, 1000)  # 50 steps per epoch: 200 steps end it after 4 of 20 epochs
    assert patch[0]["settings_patch"] == {"max_steps": 0} and "4 of 20 epochs" in patch[0]["text"]
    assert step_cap_suggestion({**settings, "max_steps": 0}, 1000) == []
    assert step_cap_suggestion({**settings, "num_epochs": 2}, 1000) == []
    assert step_cap_suggestion(settings, None) == []


def test_the_form_carries_the_stage_defaults_and_a_graph_recipe_defaults_to_the_graph() -> None:
    from backend.core.features.training.recipes import recipe_form

    def rows(**kw: Any) -> dict[str, Any]:
        return {f["key"]: f for sec in recipe_form({}, **kw) for f in sec["fields"]}

    text = rows()
    assert text["batch_size"]["default"] is not None and text["model_type"]["default"] != "graph"
    assert "model_type" not in rows(graph_bound=True)  # the bound graph decides the family


def test_a_stage_form_describes_api_fed_selects_and_multiselects(client: TestClient) -> None:
    pipeline = {
        f["key"]: f for s in client.get("/api/v1/recipes/stage-forms/data_pipeline").json() for f in s["fields"]
    }
    assert pipeline["pipeline_id"]["control"] == "select" and pipeline["pipeline_id"]["options"] is None
    assert pipeline["pipeline_id"]["options_url"] == "/data-pipelines"
    assert (pipeline["pipeline_id"]["options_value"], pipeline["pipeline_id"]["options_label"]) == ("id", "name")
    collection = {
        f["key"]: f for s in client.get("/api/v1/recipes/stage-forms/data_collection").json() for f in s["fields"]
    }
    assert collection["sources"]["control"] == "multiselect" and collection["sources"]["options"]
    split = {f["key"]: f for s in client.get("/api/v1/recipes/stage-forms/preprocessing").json() for f in s["fields"]}
    assert split["validation_split"]["control"] == "number"


def test_the_target_column_of_a_graph_recipe_is_marked_for_column_suggestions() -> None:
    rows = {f["key"]: f for section in recipes.recipe_form({}, graph_bound=True) for f in section["fields"]}
    assert rows["target_column"]["columns"] == "one"
    assert rows["learning_rate"]["columns"] is None


def _pipeline_document(dataset_path: str) -> dict[str, Any]:
    return {
        "nodes": [
            {
                "id": "pre1",
                "type": "preprocessing",
                "settings": {"dataset_path": dataset_path, "chunk_size_words": 120},
            },
            {
                "id": "train1",
                "type": "training",
                "settings": {"num_epochs": 4, "learning_rate": 0.001, "model_name": ""},
            },
            {"id": "eval1", "type": "evaluation", "settings": {"recipe_revision": "latest", "run_if": ""}},
            {"id": "draft1", "type": "training", "draft": True, "settings": {"num_epochs": 99}},
        ],
        "edges": [],
    }


def test_a_recipe_is_made_from_a_saved_pipeline(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.core.features.workspace import store as workspace_store

    dataset_id = _dataset(client)
    root = dataset_routes._controller.store.root
    document = _pipeline_document(str(root / dataset_id / "corpus.jsonl"))

    class Workspace:
        async def get_definition(self, project_id: str, definition_id: str) -> dict[str, Any]:
            if definition_id != "pl_1":
                raise workspace_store.DefinitionNotFoundError("No saved pipeline")
            return {"document": document, "revision": 3}

    monkeypatch.setattr(workspace_store, "get_workspace_store", lambda: Workspace())
    made = client.post("/api/v1/recipes/from-pipeline", json={"name": "from pl", "pipeline_id": "pl_1"})
    assert made.status_code == 201, made.text
    recipe = made.json()
    assert recipe["settings"] == {"num_epochs": 4, "learning_rate": 0.001}  # only what differs from the defaults
    assert recipe["dataset_id"] == dataset_id and recipe["dataset_version"] == "v1"
    assert recipe["stages"] == {
        "preprocessing": {"chunk_size_words": 120}
    }  # evaluation held nothing; the draft was ignored
    assert client.post("/api/v1/recipes/from-pipeline", json={"name": "x", "pipeline_id": "nope"}).status_code == 404


def test_a_graph_pipeline_takes_the_target_column_from_its_featurize_step() -> None:
    from backend.core.features.training.from_pipeline import recipe_parts

    document = {
        "nodes": [
            {"id": "f", "type": "featurize", "settings": {"target_column": "y"}},
            {"id": "g", "type": "model_graph", "settings": {"model_graph": "mg_1", "graph_revision": ""}},
            {"id": "t", "type": "training", "settings": {"model_type": "graph", "graph_task": "regression"}},
        ],
        "edges": [],
    }
    parts, _ = recipe_parts(document, lambda _p: None)
    assert parts["settings"]["target_column"] == "y" and parts["bindings"]["model_graph_id"] == "mg_1"
    assert parts["bindings"]["graph_revision"] is None


def test_a_pipeline_without_training_cannot_seed_a_recipe() -> None:
    from backend.core.features.training.from_pipeline import recipe_parts
    from backend.core.features.training.recipes import RecipeError

    with pytest.raises(RecipeError, match="no Training step"):
        recipe_parts({"nodes": [{"id": "a", "type": "evaluation", "settings": {}}], "edges": []}, lambda _p: None)


def _csv(folder: Path) -> Path:
    (folder / "t.csv").write_text("a,b\n1,2\n")
    return folder / "t.csv"


def test_a_graph_recipe_is_not_asked_for_the_model_family_and_takes_the_dataset_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = [f["key"] for s in recipes.recipe_form({}, True) for f in s["fields"]]
    assert not {"model_type", "modality", "learning_task"} & set(keys) and "graph_task" in keys
    assert "model_type" in [f["key"] for s in recipes.recipe_form({}, False) for f in s["fields"]]
    store = DatasetStore(tmp_path / "uploads", 2**20)
    meta = store.create(
        "t.csv",
        "default",
        _csv,
        {"target": {"column": "b", "task": "regression"}},
    )
    controller = recipe_controller.RecipeController(RecipeStore(tmp_path / "r2"))
    monkeypatch.setattr(dataset_routes, "_controller", DatasetController(store))
    bindings = {"model_graph_id": "mg_1", "dataset_id": meta["id"]}
    assert controller._with_dataset_target({}, bindings, "default") == {
        "target_column": "b",
        "graph_task": "regression",
    }
    typed = controller._with_dataset_target({"target_column": "a"}, bindings, "default")
    assert typed["target_column"] == "a"  # what the recipe says wins
    assert controller._with_dataset_target({}, {"dataset_id": meta["id"]}, "default") == {}  # not a graph recipe


def test_a_recipe_that_something_uses_is_deleted_only_when_forced(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.controllers import dependents

    async def used(_project: str, _recipe: str) -> list[dict[str, str]]:
        return [{"kind": "pipeline", "id": "pl_1", "name": "Gamma"}]

    monkeypatch.setattr(dependents, "users_of_recipe", used)
    recipe_id = _create(client).json()["id"]
    refused = client.delete(f"/api/v1/recipes/{recipe_id}")
    assert refused.status_code == 409 and "Gamma" in refused.json()["detail"]
    assert client.get(f"/api/v1/recipes/{recipe_id}").status_code == 200
    assert client.delete(f"/api/v1/recipes/{recipe_id}", params={"force": "true"}).status_code == 204
    assert client.get(f"/api/v1/recipes/{recipe_id}").status_code == 404


def test_a_past_revision_can_be_read_with_its_form(client: TestClient) -> None:
    """The run page links to the revision a run used; the editor shows it read only (ISS-0509)."""
    dataset_id = _dataset(client)
    recipe = _create(client, settings={"learning_rate": 0.001, "num_epochs": 2}, dataset_id=dataset_id).json()
    path = f"/api/v1/recipes/{recipe['id']}"
    client.put(path, json={"name": "small gpt", "dataset_id": dataset_id, "yaml": "learning_rate: 0.002\nnum_epochs: 3\n"})

    now = client.get(path).json()
    assert (now["revision"], now["current_revision"]) == (2, 2)
    assert [r["revision"] for r in now["revisions"]] == [2, 1] and all(r["viewable"] for r in now["revisions"])

    first = client.get(path, params={"revision": 1})
    assert first.status_code == 200, first.text
    old = first.json()
    assert (old["revision"], old["current_revision"]) == (1, 2)
    assert old["settings"] == {"learning_rate": 0.001, "num_epochs": 2} and "learning_rate: 0.001" in old["yaml"]
    assert client.get(path, params={"revision": "latest"}).json()["revision"] == 2

    form = client.get(f"{path}/form", params={"revision": 1})
    assert form.status_code == 200 and form.json()

    missing = client.get(path, params={"revision": 7})
    assert missing.status_code == 400 and "no revision 7" in missing.text
    assert client.get(path, params={"revision": "abc"}).status_code == 400
    assert client.get("/api/v1/recipes/rc_000000000000", params={"revision": 1}).status_code == 404
