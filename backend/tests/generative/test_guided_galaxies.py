"""The guided project "Galaxy painter": its pictures, and the model and form it starts with."""

from __future__ import annotations

import io
import zipfile
from statistics import mean

import numpy as np
from api.test_studio_home import API, client  # noqa: F401 (a fixture)
from fastapi.testclient import TestClient
from modelwright_generative import data_galaxies

from backend.core.pipeline.engine.job_builder import build_job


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
        return mean(
            float(p[..., 2].mean() - p[..., 0].mean()) for p in (data_galaxies._galaxy(kind, rng) for _ in range(20))
        )

    assert blueness("spiral") > 0 > blueness("elliptical")
