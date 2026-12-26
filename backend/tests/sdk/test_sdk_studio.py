"""The SDK's Model Studio and experiment calls against the real routes (in process, no network)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from api.studio_app import studio_app, template
from api.test_custom_components import GATED
from fastapi.testclient import TestClient
from modelwright import Client, ModelwrightError

from backend.api.routes import experiments as experiment_routes
from backend.core.platform.config import settings
from backend.core.tenancy.identity import auth
from backend.dependencies.training import get_experiment_service


class FakeExperiments:
    """Records what the route passes to the service."""

    def __init__(self) -> None:
        self.created: dict[str, Any] = {}
        self.actions: list[tuple[str, str]] = []

    async def create(self, project_id: str, body: dict[str, Any], user: str) -> dict[str, Any]:
        self.created = body
        return experiment_routes.ExperimentAccepted.EXAMPLE

    async def get(self, project_id: str, experiment_id: str) -> dict[str, Any]:
        return experiment_routes.Experiment.EXAMPLE

    async def control(self, project_id: str, experiment_id: str, action: str) -> dict[str, Any]:
        self.actions.append((experiment_id, action))
        return experiment_routes.Experiment.EXAMPLE

    async def page(self, project_id: str, limit: int, cursor: int) -> tuple[list[dict[str, Any]], bool]:
        return [experiment_routes.ExperimentSummary.EXAMPLE], True


@pytest.fixture
def experiments() -> FakeExperiments:
    return FakeExperiments()


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, experiments: FakeExperiments) -> Client:
    monkeypatch.setattr(settings, "CUSTOM_CODE_EXECUTION", "auto")
    monkeypatch.setattr(auth, "auth_enabled", lambda: False)
    app = studio_app(tmp_path, monkeypatch)
    app.include_router(experiment_routes.router, prefix="/api/v1")
    app.dependency_overrides[get_experiment_service] = lambda: experiments
    return Client(base_url="http://testserver/api/v1", http=TestClient(app))


def test_catalog_templates_and_validation(client: Client) -> None:
    assert client.studio.capabilities()["programs"]
    assert client.studio.components()["components"]
    assert client.studio.templates(modality="tabular")
    report = client.studio.validate(template(), dry_run=True)
    assert report["valid"] and report["dry_run"]["ok"]


def test_graphs_are_created_saved_compared_and_guarded(client: Client) -> None:
    package = template()
    graph = client.graphs.create(package)
    changed = template()
    main = changed["definitions"]["Model"]
    linear = next(n for n in main["nodes"] if n["op"].startswith("core.nn.Linear"))
    linear["params"]["bias"] = False
    saved = client.graphs.save(graph["id"], changed, base_revision=graph["revision"])
    assert saved["revision"] != graph["revision"]
    with pytest.raises(ModelwrightError) as conflict:
        client.graphs.save(graph["id"], package, base_revision="sha256:stale")
    assert conflict.value.status_code == 409
    assert [g["id"] for g in client.graphs.list()] == [graph["id"]]
    current = client.graphs.get(graph["id"])
    assert current["revision"] == saved["revision"] and current["package"]["definitions"]
    assert len(client.graphs.revisions(graph["id"])) == 2
    assert client.graphs.revision(graph["id"], graph["revision"])["definitions"]
    assert client.graphs.diff(graph["id"], base=graph["revision"])
    other = client.graphs.create(package)
    assert client.graphs.diff(graph["id"], other_graph=other["id"])
    assert client.graphs.runs(graph["id"]) == []


def test_a_custom_component_is_created_tested_and_registered(client: Client) -> None:
    component = client.custom_components.create(GATED)
    assert client.custom_components.test(component["id"], {"x": [2, 16, 14, 14]})["ok"]
    assert client.custom_components.register(component["id"])["status"] == "registered"
    assert [c["id"] for c in client.custom_components.list()] == [component["id"]]


def test_experiments_are_created_read_and_controlled(client: Client, experiments: FakeExperiments) -> None:
    arms = [{"label": "A", "model_graph": "mg_1"}, {"label": "B", "model_graph": "mg_2"}]
    accepted = client.experiments.create("Wider", "ds_1", arms, [1, 2], data_seed=3, metric="accuracy", baseline="A")
    assert accepted["id"]
    assert (experiments.created["data_seed"], experiments.created["seeds"]) == (3, [1, 2])
    assert [a["model_graph"] for a in experiments.created["arms"]] == ["mg_1", "mg_2"]
    assert client.experiments.get(accepted["id"])["arms"]
    client.experiments.control(accepted["id"], "pause")
    assert experiments.actions == [(accepted["id"], "pause")]
    page = client.experiments.list(limit=1)
    assert len(page["items"]) == 1 and page["next_cursor"] == "1"
