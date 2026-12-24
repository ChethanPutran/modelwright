"""The "New …" dialogs' field lists (ISS-0208): served by the backend, choices from the contracts and registries."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.routes import labeling, models, recipes, sweeps
from backend.api.schemas.labeling import LabelingTaskCreate
from backend.api.schemas.models import ModelVersionCreate
from backend.core.features.registry.service import TASK_LABELS
from backend.core.features.sweeps.space import UNSEARCHABLE_KEYS
from backend.core.features.training.recipes import setting_keys
from backend.core.pipeline.engine.run_insights import METRIC_LABELS


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    for module in (recipes, sweeps, labeling, models):
        app.include_router(module.router, prefix="/api/v1")
    return TestClient(app)


def _fields(client: TestClient, path: str) -> dict[str, dict[str, Any]]:
    response = client.get(f"/api/v1{path}")
    assert response.status_code == 200, response.text
    return {f["key"]: f for f in response.json()["fields"]}


def _values(field: dict[str, Any]) -> list[Any]:
    return [o["value"] for o in field["options"]]


def test_recipe_and_model_forms_name_their_pickers_and_registry_choices(client: TestClient) -> None:
    recipe = _fields(client, "/recipes/forms/create")
    assert recipe["name"]["required"] is True
    assert recipe["model_graph_id"]["source"] == "model_graphs"
    assert recipe["dataset_id"]["source"] == "datasets"

    model = _fields(client, "/models/forms/create")
    assert _values(model["task"]) == list(TASK_LABELS)
    assert model["model_uri"]["source"] == "model_artifacts"
    version = _fields(client, "/models/forms/version")
    assert version["model_uri"]["required"] is True
    assert _values(version["stage"]) == ["staging", "production", "archived"]
    ModelVersionCreate(model_uri="/m", stage=version["stage"]["options"][0]["value"])


def test_labeling_form_takes_its_choices_from_the_create_contract(client: TestClient) -> None:
    form = _fields(client, "/labeling-tasks/forms/create")
    assert _values(form["tools"]) == ["class", "box"]
    assert _values(form["queue_order"]) == ["uncertainty", "random", "sequential"]
    LabelingTaskCreate(
        name="n",
        dataset_id="ds",
        task_label="q",
        classes=["a"],
        tools=form["tools"]["default"],
        queue_order=form["queue_order"]["default"],
    )


def test_sweep_form_offers_metrics_and_training_settings(client: TestClient) -> None:
    form = _fields(client, "/sweeps/forms/create")
    assert _values(form["objective.metric"]) == list(METRIC_LABELS)
    assert form["objective.direction"]["default"] == "minimize"  # the default metric is a loss
    assert form["recipe_id"]["source"] == "recipes"
    rows = {f["key"]: f for f in form["search_space"]["item_fields"]}
    assert set(_values(rows["key"])) == setting_keys() - UNSEARCHABLE_KEYS  # not the data, place or bookkeeping
    assert _values(rows["kind"]) == ["choice", "uniform", "log_uniform", "int_uniform"]
    labels = [o["label"] for o in rows["key"]["options"]]
    assert len(labels) == len(set(labels))  # two settings called 'Task' are told apart (ISS-0258)
    # The warm-up applies only to a pruner that prunes.
    assert form["pruner.warmup_epochs"]["show_when"] == {"pruner.kind": ["median"]}
