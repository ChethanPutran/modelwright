"""ISS-0495: a project created from a template gets the template's pipeline, and its starting data and model graph."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.routes import projects as project_routes
from backend.core.engines.datasets.store import DatasetStore
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from backend.core.engines.model_studio.store import ModelGraphStore
from backend.core.features.samples import SampleProjects
from backend.core.features.samples.starters import starter
from backend.core.features.workspace import definitions
from backend.core.features.workspace import store as workspace_store
from backend.core.pipeline.engine import templates
from backend.core.platform.config import settings
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.dependencies import studio as studio_deps

API = "/api/v1"
AVAILABLE = [t.id for t in templates.TEMPLATES if not t.disabled_reason]
WITH_DATA = {
    "image_classifier": "image_folder",
    "tabular_classifier": "table",
    "time_series_forecaster": "time_series",
    "keyword_spotting": "audio_folder",
    "preference_tuning": "text",
    "rlhf": "text",
    "reasoning_grpo": "text",
    "text_to_text": "text",
    "image_generation": "image_folder",
    "image_captioning": "image_text",
    "video_classifier": "video_folder",
    "video_generation": "video_folder",
    "video_enhancement": "video_folder",
    "video_editing": "video_text",
    "autoregressive_video": "video_folder",
    "masked_video_generation": "video_folder",
    "video_world_model": "video_text",
    "audio_generation": "audio_text",
    "sound_effects": "audio_text",
    "autoregressive_sound": "audio_text",
    "text_to_speech": "audio_text",
    "text_to_music": "audio_text",
    "speech_to_speech": "audio_text",
    "speech_recognition": "audio_text",
    "speech_recognition_ctc": "audio_text",
    "symbolic_music": "text",
    "graph_classifier": "text",
    "video_text_data": "video_text",
    "unified_autoregressive": "image_text",
    "unified_diffusion": "image_text",
    "joint_audio_video": "video_text",
    "multimodal_masked": "image_text",
}


class Stores:
    def __init__(self, root: Path) -> None:
        self.datasets = DatasetStore(root / "uploads", 2**26)
        self.graphs = ModelGraphStore(root / "graphs")

    def definitions(self, project: str) -> list[dict[str, Any]]:
        async def read() -> list[dict[str, Any]]:
            store = workspace_store.get_workspace_store()
            return [await store.get_definition(project, d["id"]) for d in await store.list_definitions(project)]

        return asyncio.run(read())


@pytest.fixture
def stores(tmp_path: Path) -> Stores:
    return Stores(tmp_path)


@pytest.fixture
def client(tmp_path: Path, stores: Stores, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    resets = (identity.reset_identity_store, workspace_store.reset_workspace_store)
    for reset in resets:
        asyncio.run(reset())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "API_TOKENS", "")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    app = FastAPI()
    app.add_middleware(auth.TokenAuthMiddleware, prefix=API)
    app.include_router(project_routes.router, prefix=API)
    app.dependency_overrides[studio_deps.get_sample_projects] = lambda: SampleProjects(
        identity.get_identity_store(), stores.datasets, stores.graphs, workspace_store.get_workspace_store()
    )
    with TestClient(app) as test_client:
        yield test_client
    for reset in resets:
        asyncio.run(reset())


@pytest.mark.parametrize("template_id", AVAILABLE)
def test_every_gallery_template_creates_its_pipeline_data_and_graph(
    client: TestClient, stores: Stores, template_id: str
) -> None:
    body = {"name": "Mine", "description": "d", "pipeline_template_id": template_id}
    response = client.post(f"{API}/projects", json=body)
    assert response.status_code == 201, response.text
    project = response.json()
    assert project["name"] == "Mine" and project["description"] == "d" and project["role"] == "admin"

    [saved] = stores.definitions(project["id"])
    assert saved["id"] == project["pipeline_id"]
    nodes = saved["document"]["nodes"]
    assert [n["type"] for n in nodes] == [s.stage for s in templates.get_template(template_id).steps]
    definitions.check_document(saved["document"], definitions.stage_ids())

    datasets, graphs = stores.datasets.list(project["id"]), stores.graphs.list(project["id"])
    if template_id not in WITH_DATA:  # it collects its own data
        assert datasets == [] and graphs == []
    else:
        assert [d["kind"] for d in datasets] == [WITH_DATA[template_id]]
        used = {v for n in nodes for v in n["settings"].values() if isinstance(v, str)}
        assert datasets[0]["path"] in used and all(g["id"] in used for g in graphs)
        assert bool(graphs) == any(n["settings"].get("model_type") == "graph" for n in nodes)


def test_a_starting_point_creates_the_pipeline_it_names(client: TestClient, stores: Stores) -> None:
    project = client.post(f"{API}/projects", json={"name": "Series", "template_id": "time_series"}).json()
    [saved] = stores.definitions(project["id"])
    assert saved["name"] == "Time-series forecaster" and saved["id"] == project["pipeline_id"]

    for body in ({"name": "Empty", "template_id": "empty"}, {"name": "Plain"}):
        empty = client.post(f"{API}/projects", json=body).json()
        assert empty["pipeline_id"] is None and stores.definitions(empty["id"]) == []


def test_unusable_templates_create_no_project(client: TestClient) -> None:
    for extra, code in (
        ({"template_id": "nope"}, 404),
        ({"template_id": "copy"}, 400),
        ({"pipeline_template_id": "nope"}, 404),
        ({"pipeline_template_id": "object_detection"}, 400),
        ({"template_id": "image", "pipeline_template_id": "image_classifier"}, 422),
    ):
        assert client.post(f"{API}/projects", json={"name": "X", **extra}).status_code == code, extra
    assert asyncio.run(_names()) == ["Default"]


async def _names() -> list[str]:
    return [p["name"] for p in await identity.get_identity_store().projects_for(auth.ANONYMOUS)]


def test_a_failure_leaves_no_half_made_project(
    client: TestClient, stores: Stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(*args: Any, **kwargs: Any) -> None:
        raise ValueError("cannot save")

    monkeypatch.setattr(workspace_store.get_workspace_store(), "create_definition", fail)
    response = client.post(f"{API}/projects", json={"name": "X", "template_id": "image"})
    assert response.status_code == 400 and response.json()["detail"] == "cannot save"
    assert asyncio.run(_names()) == ["Default"]
    assert list(stores.datasets.root.iterdir()) == [] and list(stores.graphs.root.iterdir()) == []


@pytest.mark.parametrize("template_id", ["time_series_forecaster", "keyword_spotting"])
def test_featurized_starting_data_trains_the_starting_graph(
    client: TestClient, stores: Stores, template_id: str, tmp_path: Path
) -> None:
    """The graph is made before Featurize runs, so its sizes must fit what the step's settings will write."""
    from backend.core.engines.ml.modalities import get_modality
    from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph

    assert starter(template_id).generate is not None
    project = client.post(f"{API}/projects", json={"name": "X", "pipeline_template_id": template_id}).json()
    [saved] = stores.definitions(project["id"])
    config = next(n for n in saved["document"]["nodes"] if n["type"] == "featurize")["settings"]
    config = FeaturizeConfig.model_validate({k: v for k, v in config.items() if k in FeaturizeConfig.model_fields})
    out = get_modality(config.modality).require("featurize")(config.dataset_path, tmp_path / "out", config)
    [graph] = stores.graphs.list(project["id"])
    package = stores.graphs.get(graph["id"])["package"]
    result = train_graph(
        GraphTrainingParams(
            package=package, dataset_path=out["output_path"], output_dir=str(tmp_path / "model"), num_epochs=1
        )
    )
    assert result["metrics"]["val_loss"] >= 0


def test_dataset_responses_accept_every_kind_and_modality_the_store_assigns() -> None:
    """One audio dataset made GET /datasets answer 500 for the whole project: its response knew six kinds of twelve."""
    from typing import get_args

    from backend.api.routes.datasets import Dataset
    from backend.api.schemas.datasets import DatasetKind, DatasetModality
    from backend.core.engines.datasets.explorer import MODALITY
    from backend.core.engines.datasets.store import KIND_LABELS

    assert set(get_args(DatasetKind)) == set(KIND_LABELS)
    assert set(get_args(DatasetModality)) == {*MODALITY.values(), "other"}
    for kind, label in KIND_LABELS.items():
        dataset = Dataset.model_validate(
            {"id": "d", "name": "x.zip", "path": "/x", "kind": kind, "size_bytes": 1, "files": 1, "created_at": 0}
        )
        assert dataset.kind_label == label
