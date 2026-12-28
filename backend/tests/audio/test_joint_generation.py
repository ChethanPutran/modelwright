"""A clip and its sound written together, from a description, with two tokenizers."""

from __future__ import annotations

import io
import json
import random
import zipfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from first_party_plugins import registered, use
from model_studio.test_multimodal_generation import _run
from model_studio.test_multimodal_generation import test_templates_validate_and_count_their_weights as check_template

from backend.core.features.samples.mp4 import encode_mp4
from backend.core.pipeline.engine import templates

use("modelwright-audio")
from modelwright_audio import data_joint
from modelwright_audio.data_sounds import wav_bytes
from modelwright_audio.templates_joint import SOUNDING_CLIP


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[None]:
    with registered("modelwright-audio"), registered("modelwright-video"):  # it trains the video tokenizer
        yield


def test_the_writer_validates_and_counts_its_weights() -> None:
    check_template("joint_av_writer")
    assert SOUNDING_CLIP[0] == 259 + 625 + 3125 + 3 + 1


def test_a_clip_and_its_sound_are_written_together(tmp_path: Path) -> None:
    """Two tokenizers, one for the clips and one for the sounds, and one writer of the description, clip and sound."""
    data, rng, rows = tmp_path / "data", random.Random(1), []
    (data / "clips").mkdir(parents=True)
    (data / "sounds").mkdir()
    for i in range(8):
        bounces = 1 + i % 3
        frames = data_joint._clip_frames("red", 0.28, 0.5, data_joint._heights(bounces, 0.2))
        (data / "clips" / f"{i}.mp4").write_bytes(encode_mp4(frames, 200_000))
        (data / "sounds" / f"{i}.wav").write_bytes(wav_bytes(data_joint._knocks(bounces, 0.2, 260.0, rng)))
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


def test_the_pipeline_names_each_tokenizer_of_the_writer() -> None:
    joint = {s.key: s.config for s in next(t for t in templates.TEMPLATES if t.id == "joint_audio_video").steps}
    assert joint["generator"]["autoencoder"] == "@stage:clip_tokenizer:model"
    assert joint["generator"]["second_autoencoder"] == "@stage:sound_tokenizer:model"


def test_references_between_steps_point_at_the_new_node_ids() -> None:
    """ISS-0637: a template names its steps by key; the pipeline it makes gets new ids, and its references follow."""
    stages = {s.name: s for s in templates.instantiate("joint_audio_video").stages}
    writer = stages["Clip and sound writer"].config
    assert writer["autoencoder"] == f"@stage:{stages['Video tokenizer'].id}:model"
    assert writer["second_autoencoder"] == f"@stage:{stages['Sound tokenizer'].id}:model"


def test_the_generated_clips_say_what_they_show() -> None:
    _, blob = data_joint.bouncing_balls_zip()
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        rows = [json.loads(line) for line in archive.read("manifest.jsonl").decode().splitlines()]
        assert all(len(r["description"]) < 40 for r in rows) and len(rows) == data_joint.CLIPS
    knocks = data_joint._knocks(3, 0.2, 260.0, random.Random(0))
    loud = np.abs(knocks) > 0.2
    onsets = int(np.sum(loud[1:] & ~np.convolve(loud, np.ones(200), "same")[:-1].astype(bool)))
    assert onsets <= 3 and loud.any()
