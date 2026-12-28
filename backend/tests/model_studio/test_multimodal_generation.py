"""Several kinds of data in one model: a caption and a picture written in one sequence (Chameleon), filled in from
each other (4M), drawn with joint attention over words and patches (MMDiT), and a clip written with its sound."""

from __future__ import annotations

import copy
import io
import json
import random
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from backend.common.enums import NodeType
from backend.common.job_models import PreprocessingJob, TrainingJob
from backend.core.engines.ml.modalities.data import DataError
from backend.core.engines.ml.training.programs import ProgramParams, run_program
from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.multimodal_programs import Layout, Part
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.templates_multimodal import (
    CAPTION_AND_PICTURE,
    SOUNDING_CLIP,
    TEXT,
    multimodal_templates,
)
from backend.core.engines.model_studio.validator import analyze
from backend.core.engines.runs.models import Pipeline, PipelineEdge, PipelineNode
from backend.core.features.samples import data_multimodal
from backend.core.features.samples.data_sounds import wav_bytes
from backend.core.features.samples.mp4 import encode_mp4
from backend.core.pipeline.engine.artifact_resolver import resolve_job_inputs
from backend.core.pipeline.engine.templates_library import LIBRARY_TEMPLATES
from backend.core.platform.config import settings


def _template(name: str) -> dict[str, Any]:
    template = get_template(name)
    assert template is not None
    return copy.deepcopy(template["package"])


def _run(program: str, graph: str | dict[str, Any], data: Path, out: Path, **options: Any) -> dict[str, Any]:
    return run_program(
        ProgramParams(
            program=program,
            package=_template(graph) if isinstance(graph, str) else graph,
            dataset_path=str(data),
            output_dir=str(out),
            device="cpu",
            batch_size=4,
            num_epochs=1,
            learning_rate=1e-3,
            validation_split=0.25,
            options=options,
        )
    )


@pytest.fixture(scope="module")
def pictures(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Twelve captioned pictures and a picture tokenizer trained on them for a moment."""
    folder = tmp_path_factory.mktemp("pictures")
    (folder / "data" / "images").mkdir(parents=True)
    rng, rows = random.Random(0), []
    for i in range(12):
        colour, shape, place, size = (
            rng.choice(list(v)) for v in ("red blue".split(), data_multimodal.SHAPES, ("left", "right"), ("big",))
        )
        data_multimodal.picture(colour, shape, place, size, (0.0, 0.0)).save(folder / "data" / "images" / f"{i}.png")
        rows.append({"image": f"images/{i}.png", "caption": f"a {size} {colour} {shape} on the {place}"})
    (folder / "data" / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    result = _run("tokenizer", "picture_tokenizer", folder / "data", folder / "tokenizer")
    assert result["data_kind"] == "tokenizer_image"
    return folder


@pytest.mark.parametrize("name", [t["id"] for t in multimodal_templates()])
def test_templates_validate_and_count_their_weights(name: str) -> None:
    a = analyze(ModelPackage.model_validate(_template(name)))
    assert not a.errors, [d.message for d in a.errors]
    scope: dict[str, Any] = {"__name__": "generated"}
    exec(compile(generate(a)["files"]["model.py"], "<model>", "exec"), scope)  # code the platform generated
    model = scope["build_model"]()
    assert sum(p.numel() for p in model.parameters()) == sum(a.param_counts.values())
    assert sum(a.param_counts.values()) < 2_500_000  # small enough for a CPU
    if name == "unified_flow":  # the narrow node keeps the patches of the joint sequence, after the letters
        velocity = model(torch.randn(2, 3, 32, 32), torch.rand(2), torch.randint(0, 259, (2, TEXT)))
        assert velocity.shape == (2, 3, 32, 32)


def test_the_parts_share_one_vocabulary_with_a_begin_for_each() -> None:
    layout = Layout([Part("caption", 4, 0, 259), Part("image", 3, 259, 625)])
    assert (layout.vocab, layout.length) == (CAPTION_AND_PICTURE[0], 9)
    rows = [torch.tensor([[1, 2, 3, 258]]), torch.tensor([[0, 5, 624]])]
    begin_caption, begin_image = layout.begins
    assert layout.sequence(rows, [1, 0]).tolist() == [[begin_image, 259, 264, 883, begin_caption, 1, 2, 3, 258]]
    assert layout.spans([1, 0]) == {1: (1, 4), 0: (5, 9)}
    assert SOUNDING_CLIP[0] == 259 + 625 + 3125 + 3 + 1


@pytest.mark.parametrize(("program", "graph", "more"), [
    ("multimodal_autoregressive", "unified_writer", {"order": "random"}),
    ("multimodal_masked", "multimodal_filler", {"steps": 3}),
])  # fmt: skip
def test_one_model_makes_the_picture_from_the_caption_and_the_caption_from_the_picture(
    pictures: Path, tmp_path: Path, program: str, graph: str, more: dict[str, Any]
) -> None:
    folder = str(pictures / "tokenizer")
    result = _run(program, graph, pictures / "data", tmp_path, parts="caption+image", autoencoder=folder, **more)
    assert result["vocabulary"] == CAPTION_AND_PICTURE[0] and result["sequence_length"] == CAPTION_AND_PICTURE[1]
    assert result["parts"] == ["caption", "image"] and result["data_kind"] == f"{program}_image"
    assert 0 <= result["image_to_caption_exact"] <= 1 and np.isfinite(result["caption_to_image_psnr"])
    layout = json.loads((tmp_path / "multimodal.json").read_text())
    assert [p["field"] for p in layout["parts"]] == ["caption", "image"]
    assert layout["parts"][1]["tokenizer"] == "autoencoder" and layout["parts"][1]["grid"] == [8, 8]
    assert (tmp_path / "autoencoder" / "spec.json").exists()
    written = json.loads((tmp_path / "written.json").read_text())
    assert written and {"from", "to", "wanted", "written"} <= set(written[0])
    assert any(w["to"] == "caption" and w["wanted"].startswith("a big ") for w in written)  # whole captions
    assert list((tmp_path / "pictures").glob("*.png"))  # the pictures drawn from held-out captions


def test_the_diffusion_transformer_attends_to_the_words_and_the_picture_together(
    pictures: Path, tmp_path: Path
) -> None:
    result = _run(
        "flow_matching",
        "unified_flow",
        pictures / "data",
        tmp_path,
        target_field="image",
        input_map="text:caption",
        steps=2,
    )
    assert result["conditions"] == ["text"] and np.isfinite(result["moment_gap"])
    a = analyze(ModelPackage.model_validate(_template("unified_flow")))
    assert "picture_part" in a.param_counts or any(n.id == "picture_part" for n in a.definition.nodes)


def test_wrong_settings_say_what_to_change(pictures: Path, tmp_path: Path) -> None:
    folder = str(pictures / "tokenizer")
    data = pictures / "data"
    with pytest.raises(DataError, match="parts=caption\\+image"):
        _run("multimodal_autoregressive", "unified_writer", data, tmp_path, autoencoder=folder)
    with pytest.raises(DataError, match="needs a trained tokenizer in autoencoder"):
        _run("multimodal_autoregressive", "unified_writer", data, tmp_path, parts="caption+image")
    with pytest.raises(DataError, match="Record 1 has no field 'colour'"):
        _run("multimodal_autoregressive", "unified_writer", data, tmp_path, parts="caption+colour", autoencoder=folder)
    texts = tmp_path / "texts.jsonl"
    texts.write_text(json.dumps({"caption": "a red circle", "colour": "red"}) + "\n")
    with pytest.raises(DataError, match="One part or more must be files"):
        _run("multimodal_autoregressive", "unified_writer", texts, tmp_path, parts="caption+colour")
    small = _template("unified_writer")
    for node in small["definitions"]["Model"]["nodes"]:
        if node["id"] == "head":
            node["params"]["out_features"] = 100
    with pytest.raises(DataError, match="Set the embedding and the last layer to 887"):
        _run("multimodal_autoregressive", small, data, tmp_path, parts="caption+image", autoencoder=folder)


def test_a_clip_and_its_sound_are_written_together(tmp_path: Path) -> None:
    """Two tokenizers, one for the clips and one for the sounds, and one writer of the description, clip and sound."""
    data, rng, rows = tmp_path / "data", random.Random(1), []
    (data / "clips").mkdir(parents=True)
    (data / "sounds").mkdir()
    for i in range(8):
        bounces = 1 + i % 3
        frames = data_multimodal._clip_frames("red", 0.28, 0.5, data_multimodal._heights(bounces, 0.2))
        (data / "clips" / f"{i}.mp4").write_bytes(encode_mp4(frames, 200_000))
        (data / "sounds" / f"{i}.wav").write_bytes(wav_bytes(data_multimodal._knocks(bounces, 0.2, 260.0, rng)))
        rows.append({"description": f"bounces {bounces}", "clip": f"clips/{i}.mp4", "sound": f"sounds/{i}.wav"})
    (data / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    clip = _run("tokenizer", "video_tokenizer", data, tmp_path / "clip_tokenizer")
    sound = _run("tokenizer", "sound_tokenizer", data, tmp_path / "sound_tokenizer")
    assert (clip["data_kind"], sound["data_kind"]) == ("tokenizer_video", "tokenizer_audio")
    result = _run(
        "multimodal_autoregressive", "joint_av_writer", data, tmp_path / "writer", parts="description+clip+sound",
        autoencoder=str(tmp_path / "clip_tokenizer"), second_autoencoder=str(tmp_path / "sound_tokenizer"),
    )  # fmt: skip
    assert result["vocabulary"] == SOUNDING_CLIP[0] and result["sequence_length"] == SOUNDING_CLIP[1]
    assert np.isfinite(result["description_to_clip_psnr"]) and result["clip_to_sound_gap"] >= 0
    assert "sound_to_description_exact" not in result  # written in a fixed order: description, clip, sound
    assert (tmp_path / "writer" / "autoencoder_2" / "spec.json").exists()


def test_the_second_tokenizer_is_wired_only_for_multimodal_tokens() -> None:
    first, second, writer = TrainingJob(), TrainingJob(), TrainingJob()
    p = Pipeline(name="joint")
    p.add_node(PipelineNode(id="prep", name="prep", type=NodeType.DATA_PROCESSING, job=PreprocessingJob()))
    for node_id, job in (("clips", first), ("sounds", second), ("writer", writer)):
        p.add_node(PipelineNode(id=node_id, name=node_id, type=NodeType.MODEL_TRAINING, job=job))
    for a, b in (("prep", "clips"), ("clips", "sounds"), ("sounds", "writer")):
        p.add_edge(PipelineEdge(source=a, target=b))
    runtime = Path(settings.RUNTIME_PATH)
    p.nodes["prep"].metadata["output"] = {"output_path": str(runtime / "data")}
    p.nodes["clips"].metadata["output"] = {"model_path": str(runtime / "clips")}
    p.nodes["sounds"].metadata["output"] = {"model_path": str(runtime / "sounds")}
    writer.config.latent_space, writer.config.graph_task = True, "multimodal_autoregressive"
    writer.config.autoencoder, writer.config.second_autoencoder = "@stage:clips:model", "@stage:sounds:model"
    wired = resolve_job_inputs(writer, p, "writer")
    assert (wired["config.autoencoder"], wired["config.second_autoencoder"]) == (
        str(runtime / "clips"),
        str(runtime / "sounds"),
    )
    writer.config.graph_task, writer.config.autoencoder, writer.config.second_autoencoder = (
        "token_autoregressive",
        "",
        "",
    )
    assert "config.second_autoencoder" not in resolve_job_inputs(writer, p, "writer")


def test_the_pipelines_name_each_tokenizer_of_the_joint_writer() -> None:
    templates = {t.id: t for t in LIBRARY_TEMPLATES}
    joint = {s.key: s.config for s in templates["joint_audio_video"].steps}
    assert joint["generator"]["autoencoder"] == "@stage:clip_tokenizer:model"
    assert joint["generator"]["second_autoencoder"] == "@stage:sound_tokenizer:model"
    for name in ("unified_autoregressive", "unified_diffusion", "multimodal_masked"):
        assert templates[name].modality == "multimodal"


def test_the_generated_data_says_what_it_shows() -> None:
    _, blob = data_multimodal.captioned_pictures_zip()

    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        rows = [json.loads(line) for line in archive.read("manifest.jsonl").decode().splitlines()]
        assert len(rows) == data_multimodal.PICTURES and all(len(r["caption"]) < 40 for r in rows)
        assert len({r["caption"] for r in rows}) == 4 * 3 * 5 * 2
    _, blob = data_multimodal.bouncing_balls_zip()
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        rows = [json.loads(line) for line in archive.read("manifest.jsonl").decode().splitlines()]
        assert all(len(r["description"]) < 40 for r in rows) and len(rows) == data_multimodal.CLIPS
    knocks = data_multimodal._knocks(3, 0.2, 260.0, random.Random(0))
    loud = np.abs(knocks) > 0.2
    onsets = int(np.sum(loud[1:] & ~np.convolve(loud, np.ones(200), "same")[:-1].astype(bool)))
    assert onsets <= 3 and loud.any()
