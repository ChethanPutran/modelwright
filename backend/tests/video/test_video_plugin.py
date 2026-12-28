"""The ``modelwright-video`` plugin: clips with texts, its templates and samples, and the platform without it."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from api.test_project_from_template import API, check_featurized_start, client, stores  # noqa: F401 (fixtures)
from fastapi.testclient import TestClient
from first_party_plugins import registered, use, without_plugin_entries
from ml.test_image_text import _video_rows
from model_studio.test_model_studio import _build, _model, _node, _template
from model_studio.test_modern_components import (
    test_every_template_validates_and_passes_gradients_to_every_weight as check_gradients,
)

from backend.core.engines.ml.modalities import get_modality
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from backend.core.engines.ml.modalities.image_text.data import PairError, accepts
from backend.core.engines.model_studio import templates as graph_templates
from backend.core.engines.model_studio.instantiate import TemplateNotFoundError, instantiate
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.validator import analyze, report
from backend.core.pipeline.engine import templates
from backend.core.pipeline.engine.stage_catalog import stage_catalog
from backend.core.platform.first_party import provider

use("modelwright-video")
from modelwright_video.pipelines import PIPELINE_TEMPLATES
from modelwright_video.templates_clips import clip_templates
from modelwright_video.templates_questions import question_templates
from modelwright_video.templates_tokens import token_templates
from modelwright_video.templates_video import video_templates

HINT = "install or enable the Video plugin on the Plugins screen"
GRAPHS = {t["id"] for t in [*clip_templates(), *question_templates(), *video_templates(), *token_templates()]}


@pytest.fixture
def plugin() -> Iterator[None]:
    with registered("modelwright-video"):
        yield


def test_video_text_is_registered_featurizable_and_left_alone_by_the_other_readers(
    plugin: None, tmp_path: Path
) -> None:
    from modelwright_video.video_text.data import accepts as video_accepts

    from backend.core.engines.ml.modalities.image.data import accepts as image_accepts

    modality = get_modality("video_text")
    assert modality.available and modality.trainable and modality.featurize is not None
    root = _video_rows(tmp_path / "raw")
    assert video_accepts(root) and not accepts(root)  # not an image-text dataset
    assert not image_accepts(root)  # the image folder reader leaves any manifest.jsonl folder alone


def test_video_text_featurize_drops_bad_rows_and_copies_clips_once(plugin: None, tmp_path: Path) -> None:
    from modelwright_video.video_text.data import read_pairs as read_video_pairs

    root = _video_rows(tmp_path / "raw")
    config = FeaturizeConfig(modality="video_text", max_video_seconds=5, validation_split=0.0)
    result = get_modality("video_text").require("featurize")(str(root), tmp_path / "clean", config)
    stats = result["stats"]
    assert stats["pairs"] == 3 and stats["videos"] == 2
    assert stats["dropped"] == {
        "duplicate": 1,
        "too_long": 1,
        "undecodable_video": 2,
        "missing_video": 1,
        "empty_caption": 1,
    }
    pairs = read_video_pairs(tmp_path / "clean")
    assert [(p.caption, p.split) for p in pairs] == [
        ("a red clip", "train"),
        ("again red", "train"),
        ("a blue clip", "test"),
    ]
    assert pairs[0].video == pairs[1].video and pairs[0].video.suffix == ".mp4"
    assert pairs[0].extra["source"] == "x" and 0.5 < pairs[0].extra["duration"] < 2
    assert len(list((tmp_path / "clean" / "videos").iterdir())) == 2
    assert [p.caption for p in read_video_pairs(tmp_path / "clean", "test")] == ["a blue clip"]
    with pytest.raises(PairError, match="is missing, outside the dataset or not a video"):
        read_video_pairs(root)


def test_3d_components_agree_with_pytorch_on_strides_and_windows(plugin: None) -> None:
    """Conv3d (kernel (1, 3, 3), stride (2, 2, 2)), MaxPool3d (2, 3, 3) and AdaptiveAvgPool3d (2, 1, 1) on [2, 3, 9, 20, 20]."""
    package = _template("small_3d_cnn")
    model = _model(package)
    model["inputs"][0]["type"]["shape"] = ["B", 3, 9, 20, 20]
    _node(package, "conv1")["params"].update({"kernel_size_time": 1, "padding_time": 0, "stride": 2, "stride_time": 2})
    _node(package, "pool1")["params"].update({"kernel_size": 3, "kernel_size_time": 2})
    _node(package, "gap")["params"].update({"output_time": 2})
    _node(package, "head")["params"]["in_features"] = 64
    analysis = analyze(ModelPackage.model_validate(package))
    result = report(analysis)
    assert result["valid"], result["diagnostics"]
    module = _build(package)
    out = module(torch.rand(2, 3, 9, 20, 20))
    assert result["summary"]["parameters"] == sum(p.numel() for p in module.parameters())
    assert list(out.shape) == [2, 2]
    assert module.conv1.kernel_size == (1, 3, 3) and module.conv1.stride == (2, 2, 2)
    assert module.pool1.kernel_size == (2, 3, 3) and module.gap.output_size == (2, 1, 1)


@pytest.mark.parametrize("template_id", [t["id"] for t in video_templates()])
def test_every_generator_passes_gradients_to_every_weight(plugin: None, template_id: str) -> None:
    check_gradients(template_id)


def test_the_classifier_starts_with_data_that_trains_its_graph(
    plugin: None, client: TestClient, stores: object, tmp_path: Path
) -> None:
    check_featurized_start(client, stores, "video_classifier", tmp_path)  # type: ignore[arg-type]


def test_what_moved_is_named_in_the_first_party_list(plugin: None) -> None:
    video = provider("modality", "video")
    assert video is not None and set(video.provides["graph_template"]) == GRAPHS
    assert set(video.provides["pipeline_template"]) == {t.id for t in PIPELINE_TEMPLATES}


def test_without_the_plugin_the_platform_names_it(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    moved = {t.id for t in PIPELINE_TEMPLATES}
    monkeypatch.setattr(templates, "TEMPLATES", [t for t in templates.TEMPLATES if t.id not in moved])
    left = [t for t in graph_templates.TEMPLATES if t["id"] not in GRAPHS]
    monkeypatch.setattr(graph_templates, "TEMPLATES", left)
    with without_plugin_entries("modality"):
        for template in moved:
            assert HINT in str(templates.missing_reason(template))
        missing = client.post(f"{API}/projects", json={"name": "X", "pipeline_template_id": "video_generation"})
        assert missing.status_code == 404 and HINT in missing.json()["detail"]
        for stage in ("featurize", "training"):
            fields = next(s for s in stage_catalog() if s["id"] == stage)["fields"]
            options = {o["value"]: o for o in next(f for f in fields if f["key"] == "modality")["options"]}
            assert options["video"]["note"] == HINT and options["video_text"]["disabled"]
        with pytest.raises(ValueError, match=HINT):
            get_modality("video")
        with pytest.raises(TemplateNotFoundError, match=HINT):
            instantiate("video_tokenizer", {}, "tokenizer", None, None)
