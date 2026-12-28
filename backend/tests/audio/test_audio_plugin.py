"""The ``modelwright-audio`` plugin: recordings with texts, its templates and samples, and the platform without it."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from api.test_project_from_template import API, check_featurized_start, client, stores  # noqa: F401 (fixtures)
from fastapi.testclient import TestClient
from first_party_plugins import registered, use, without_plugin_entries
from ml.test_image_text import _audio_rows
from pipeline_engine.test_pipeline_templates import _client

from backend.core.engines.ml.modalities import get_modality
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from backend.core.engines.ml.modalities.image_text.data import PairError, accepts
from backend.core.engines.model_studio import templates as graph_templates
from backend.core.pipeline.engine import templates
from backend.core.pipeline.engine.stage_catalog import stage_catalog

use("modelwright-audio")
from modelwright_audio.pipelines import PIPELINE_TEMPLATES

HINT = "install or enable the Audio plugin on the Plugins screen"


@pytest.fixture
def plugin() -> Iterator[None]:
    with registered("modelwright-audio"):
        yield


def test_audio_text_is_cleaned_and_read(plugin: None, tmp_path: Path) -> None:
    from modelwright_audio.audio_text.data import accepts as audio_accepts
    from modelwright_audio.audio_text.data import read_pairs as read_audio_pairs

    modality = get_modality("audio_text")
    assert modality.available and not modality.trainable
    root = _audio_rows(tmp_path / "raw")
    assert audio_accepts(root) and not accepts(root)
    result = modality.require("featurize")(
        str(root), tmp_path / "clean", FeaturizeConfig(modality="audio_text", max_audio_seconds=5, validation_split=0.0)
    )
    assert result["stats"]["pairs"] == 3 and result["stats"]["audios"] == 2
    assert result["stats"]["dropped"] == {
        "duplicate": 1,
        "too_long": 1,
        "undecodable_audio": 1,
        "missing_audio": 1,
        "empty_transcript": 1,
    }
    pairs = read_audio_pairs(tmp_path / "clean")
    assert [(p.transcript, p.split) for p in pairs] == [
        ("hello world", "train"),
        ("second take", "train"),
        ("goodbye", "test"),
    ]
    assert pairs[0].extra["language"] == "en" and pairs[0].extra["sample_rate"] == 8000
    assert 0.9 < pairs[0].extra["duration"] < 1.1 and pairs[0].audio == pairs[1].audio
    with pytest.raises(PairError, match="missing, outside the dataset or not audio"):
        read_audio_pairs(root)


def test_keyword_spotting_turns_clips_into_spectrograms_before_the_graph_is_trained_and_served(plugin: None) -> None:
    body = _client().post("/pipelines/templates/keyword_spotting/instantiate").json()
    stages = body["stages"]
    assert [s["type"] for s in stages] == ["featurize", "model_graph", "training", "evaluation", "deployment"]
    assert stages[0]["config"]["modality"] == "audio"
    assert stages[2]["config"]["graph_task"] == "classification"
    assert templates.check_templates([t for t in templates.TEMPLATES if t.id == "keyword_spotting"]) == []


def test_keyword_spotting_starts_with_data_that_trains_its_graph(
    plugin: None, client: TestClient, stores: object, tmp_path: Path
) -> None:
    check_featurized_start(client, stores, "keyword_spotting", tmp_path)  # type: ignore[arg-type]


def test_without_the_plugin_the_platform_names_it(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    moved = {t.id for t in PIPELINE_TEMPLATES}
    monkeypatch.setattr(templates, "TEMPLATES", [t for t in templates.TEMPLATES if t.id not in moved])
    with without_plugin_entries("modality"):
        for template in moved:
            assert HINT in str(templates.missing_reason(template))
        missing = client.post(f"{API}/projects", json={"name": "X", "pipeline_template_id": "text_to_speech"})
        assert missing.status_code == 404 and HINT in missing.json()["detail"]
        for stage in ("featurize", "training"):
            fields = next(s for s in stage_catalog() if s["id"] == stage)["fields"]
            options = {o["value"]: o for o in next(f for f in fields if f["key"] == "modality")["options"]}
            assert options["audio"]["note"] == HINT and options["audio_text"]["disabled"]
        assert templates.check_templates() == []  # nothing left in the core needs the plugin
        with pytest.raises(ValueError, match=HINT):
            get_modality("audio")


def test_a_template_that_needs_the_video_plugin_names_it(
    plugin: None, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The audio plugin loads without the video one; only starting from its joint template needs both."""
    left = [t for t in graph_templates.TEMPLATES if t["id"] != "video_tokenizer"]
    monkeypatch.setattr(graph_templates, "TEMPLATES", left)
    response = client.post(f"{API}/projects", json={"name": "X", "pipeline_template_id": "joint_audio_video"})
    assert response.status_code == 400
    assert "install or enable the Video plugin on the Plugins screen" in response.json()["detail"]
