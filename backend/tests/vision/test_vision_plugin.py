"""The ``modelwright-vision`` plugin: labelled boxes, captioning graphs and Street eyes, and the platform without it."""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from collections.abc import Iterator
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import pytest
from api.test_studio_home import API, client  # noqa: F401 (a fixture)
from fastapi.testclient import TestClient
from first_party_plugins import registered, use, without_plugin_entries
from ml.test_image_text import _annotated, _image
from model_studio.test_language_templates import _package
from PIL import Image

from backend.common.job_models import TrainingJob
from backend.core.engines.ml.backends import load_trainer
from backend.core.engines.ml.modalities import get_modality
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from backend.core.engines.ml.modalities.image_text.data import PairError, accepts
from backend.core.engines.ml.training.programs import ProgramParams, run_program
from backend.core.features.stages.training import TrainingHandler
from backend.core.pipeline.engine import templates
from backend.core.pipeline.engine.job_builder import build_job
from backend.core.pipeline.engine.stage_catalog import stage_catalog
from backend.core.platform.first_party import provider

use("modelwright-vision")
from modelwright_vision import data_street
from modelwright_vision.content import PIPELINE_TEMPLATES
from modelwright_vision.templates import vision_templates

HINT = "install or enable the Vision plugin on the Plugins screen"


@pytest.fixture
def plugin() -> Iterator[None]:
    with registered("modelwright-vision"):
        yield


@pytest.fixture(autouse=True)
def _installed(request: pytest.FixtureRequest) -> None:
    """Every test but the ones about its absence runs with the plugin."""
    if "without" not in request.node.name:
        request.getfixturevalue("plugin")


def test_image_annotation_clips_boxes_scales_them_with_the_image_and_counts_drops(tmp_path: Path) -> None:
    from modelwright_vision.image_annotation.data import accepts as ann_accepts
    from modelwright_vision.image_annotation.data import read_images

    modality = get_modality("image_annotation")
    assert modality.available and not modality.trainable
    root = _annotated(tmp_path / "raw")
    assert ann_accepts(root) and not accepts(root)
    result = modality.require("featurize")(
        str(root),
        tmp_path / "clean",
        FeaturizeConfig(modality="image_annotation", max_image_side=100, validation_split=0.0),
    )
    stats = result["stats"]
    assert stats["images"] == 3 and stats["boxes"] == 3 and stats["negatives"] == 1
    assert stats["classes"] == {"cat": 1, "dog": 2}
    assert stats["dropped"] == {
        "invalid_box": 3,
        "box_outside_image": 1,
        "duplicate_image": 1,
        "undecodable_image": 1,
        "missing_image": 1,
    }
    images = read_images(tmp_path / "clean")
    first = images[0]
    assert Image.open(first.image).size == (100, 50)  # 200x100 scaled by 0.5, the boxes with it
    assert [(b.label, b.x, b.y, b.width, b.height) for b in first.boxes] == [
        ("cat", 5.0, 5.0, 25.0, 20.0),
        ("dog", 75.0, 30.0, 25.0, 20.0),
    ]
    assert [(i.split, len(i.boxes)) for i in images] == [("train", 2), ("test", 1), ("train", 0)]
    assert [len(i.boxes) for i in read_images(tmp_path / "clean", "test")] == [1]


def test_read_images_refuses_malformed_rows(tmp_path: Path) -> None:
    from modelwright_vision.image_annotation.data import read_images

    root = tmp_path / "d"
    _image(root / "images" / "a.png", (1, 2, 3))
    for row, message in (
        ({"image": "images/x.png", "annotations": []}, "missing or outside"),
        ({"image": "images/a.png", "annotations": "cat"}, "must be a list"),
        ({"image": "images/a.png", "annotations": [{"label": "c", "bbox": [0, 0, -1, 2]}]}, "needs a label and a bbox"),
        (
            {
                "image": "images/a.png",
                "width": 10,
                "height": 10,
                "annotations": [{"label": "c", "bbox": [5, 5, 10, 10]}],
            },
            "outside the 10x10 image",
        ),
    ):
        (root / "annotations.jsonl").write_text(json.dumps(row) + "\n")
        with pytest.raises(PairError, match=message):
            read_images(root)


def test_the_image_question_template_trains_and_serves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import base64
    import io

    from model_studio.test_graph_model_stages import _server
    from model_studio.test_records_program import _dataset, _image

    from backend.core.engines.ml.serving.deploy import build_context

    package = _package("image_question_classifier")
    next(n for n in package["definitions"]["Model"]["nodes"] if n["id"] == "head")["params"]["out_features"] = 2
    result = run_program(
        ProgramParams(
            program="records",
            package=package,
            dataset_path=str(_dataset(tmp_path / "data")),
            output_dir=str(tmp_path / "model"),
            learning_rate=3e-3,
            batch_size=8,
            num_epochs=4,
            device="cpu",
            validation_split=0.25,
            options={"input_map": "image:photo"},
        )
    )
    history = result["history"]
    assert history[-1]["train_loss"] < history[0]["train_loss"], history
    client = _server(build_context(str(tmp_path / "model"), tmp_path / "ctx"), monkeypatch)
    buffer = io.BytesIO()
    _image("red", np.random.RandomState(3)).save(buffer, format="PNG")
    record = {"photo": base64.b64encode(buffer.getvalue()).decode(), "question": "what colour is it"}
    response = client.post("/predict", json={"records": [record]})
    assert response.status_code == 200, response.text
    assert response.json()["predictions"][0]["label"] in ("red", "blue")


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


def test_street_pictures_are_named_by_captions_the_model_can_write() -> None:
    made = data_street.street_zip()[1]
    assert made == data_street.street_zip()[1]
    archive = zipfile.ZipFile(io.BytesIO(made))
    rows = [json.loads(line) for line in archive.read("manifest.jsonl").decode().splitlines()]
    assert {row["image"] for row in rows} == set(archive.namelist()) - {"manifest.jsonl"}
    captions = [row["caption"] for row in rows]
    assert len(captions) == data_street.STREET_PICTURES and max(map(len, captions)) < 64  # with the end mark
    assert 0.2 < mean("empty" in caption for caption in captions) < 0.3


def test_what_moved_is_named_in_the_first_party_list() -> None:
    vision = provider("training_backend", "hf-vlm")
    assert vision is not None and set(vision.provides["graph_template"]) == {t["id"] for t in vision_templates()}
    assert set(vision.provides["pipeline_template"]) == {t.id for t in PIPELINE_TEMPLATES}
    family = _options("model_type")["vlm"]
    assert not family.get("disabled")


def _options(key: str) -> dict[str, dict[str, Any]]:
    fields = next(s for s in stage_catalog() if s["id"] == "training")["fields"]
    return {o["value"]: o for o in next(f for f in fields if f["key"] == key)["options"]}


def test_without_the_plugin_the_platform_names_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    moved = {t.id for t in PIPELINE_TEMPLATES}
    monkeypatch.setattr(templates, "TEMPLATES", [t for t in templates.TEMPLATES if t.id not in moved])
    monkeypatch.setattr("backend.core.features.stages.training.ensure_plugins_loaded", lambda: None)
    with without_plugin_entries("modality"), without_plugin_entries("training_backend"):
        assert HINT in str(templates.missing_reason("image_captioning"))
        assert _options("model_type")["vlm"]["note"] == HINT and _options("model_type")["vlm"]["disabled"]
        assert _options("modality")["image_annotation"]["note"] == HINT
        assert not _options("modality")["image_text"].get("disabled")  # a graph still trains on captions
        with pytest.raises(ValueError, match=HINT):
            get_modality("image_annotation")
        with pytest.raises(ValueError, match=HINT):
            load_trainer("hf-vlm")
        settings = {"modality": "image_text", "model_type": "vlm", "model_name": "x/y", "dataset_path": str(tmp_path)}
        job = build_job("training", settings, "Training")
        assert isinstance(job, TrainingJob)
        with pytest.raises(ValueError, match=HINT):
            asyncio.run(TrainingHandler()._execute(job))
