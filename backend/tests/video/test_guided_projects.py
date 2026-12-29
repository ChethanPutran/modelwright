"""The plugin's guided projects: Storm watch and Forest camera start with data and settings that fit their models."""

from __future__ import annotations

import io
import json
import random
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from api.test_studio_home import API, client  # noqa: F401 (a fixture)
from fastapi.testclient import TestClient
from first_party_plugins import registered, use

from backend.core.pipeline.engine.job_builder import build_job

use("modelwright-video")
from modelwright_video import data_storms, data_wildlife


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[None]:
    with registered("modelwright-video"):
        yield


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
