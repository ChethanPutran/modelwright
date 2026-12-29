"""Video frame sampling, the featurize stage for video and training an image graph on the frames (CPU, a few seconds)."""

from __future__ import annotations

import base64
import copy
import io
import json
import zipfile
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest
from first_party_plugins import registered, use

from backend.core.engines.ml.modalities.data import DataError, frame_groups, split_indices
from backend.core.engines.ml.modalities.video.frames import frame_indices, load_clip_pixels

use("modelwright-video")
from modelwright_video.frames import sample_frames


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[None]:
    with registered("modelwright-video"):
        yield

FRAMES = 8
SIDE = 16
COLOURS = {"red": (220, 20, 20), "blue": (20, 20, 220)}


def _clip(path: Path, rgb: tuple[int, int, int], seed: int, frames: int = FRAMES) -> Path:
    import av

    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=8)
        stream.codec_context.width = stream.codec_context.height = SIDE
        stream.codec_context.pix_fmt = "yuv420p"
        for _ in range(frames):
            arr = np.clip(np.array(rgb) + rng.integers(-20, 20, size=(SIDE, SIDE, 3)), 0, 255).astype(np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def _videos(root: Path, clips_per_class: int = 4) -> Path:
    for name, rgb in COLOURS.items():
        for i in range(clips_per_class):
            _clip(root / name / f"clip{i}.mp4", rgb, seed=i)
    return root


def test_frame_indices_are_evenly_spaced_and_cover_short_clips() -> None:
    assert frame_indices(100, 4) == [0, 33, 66, 99]
    assert frame_indices(3, 8) == [0, 1, 2]
    assert frame_indices(0, 8) == []


def test_sampled_frames_form_an_image_folder_per_class(tmp_path: Path) -> None:
    from PIL import Image

    result = sample_frames(str(_videos(tmp_path / "v", 2)), tmp_path / "out", frames_per_clip=4, frame_size=24)
    out = Path(result["output_path"])
    assert result["stats"]["clips"] == 4 and result["stats"]["frames"] == 16
    assert result["stats"]["classes"] == ["blue", "red"]
    assert sorted(p.name for p in (out / "red").iterdir()) == [f"clip{c}_f{k}.png" for c in range(2) for k in range(4)]
    with Image.open(out / "red" / "clip0_f0.png") as img:
        assert img.size == (24, 24)
        r, _, b = np.asarray(img.convert("RGB"), dtype=np.float32).mean(axis=(0, 1))
    assert r > 150 > b  # colour survives encoding and decoding


def test_sampling_rejects_empty_single_class_and_unreadable_folders(tmp_path: Path) -> None:
    (tmp_path / "empty" / "a").mkdir(parents=True)
    with pytest.raises(DataError, match="has no videos"):
        sample_frames(str(tmp_path / "empty"), tmp_path / "o")
    with pytest.raises(DataError, match="not found"):
        sample_frames(str(tmp_path / "missing"), tmp_path / "o")

    _clip(tmp_path / "one" / "red" / "a.mp4", COLOURS["red"], seed=0)
    with pytest.raises(DataError, match="at least two class folders"):
        sample_frames(str(tmp_path / "one"), tmp_path / "o")

    _videos(tmp_path / "bad", 1)
    (tmp_path / "bad" / "blue" / "broken.mp4").write_bytes(b"not a video")
    with pytest.raises(DataError, match=r"Cannot read video .*broken\.mp4"):
        sample_frames(str(tmp_path / "bad"), tmp_path / "o")


def test_featurized_frames_train_an_image_graph(tmp_path: Path) -> None:
    from backend.core.engines.model_studio.templates import get_template
    from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph

    out = sample_frames(str(_videos(tmp_path / "v")), tmp_path / "frames", frames_per_clip=FRAMES, frame_size=SIDE)
    template = get_template("small_resnet_cnn")
    assert template is not None
    package = copy.deepcopy(template["package"])
    head = next(n for n in package["definitions"]["Model"]["nodes"] if n["id"] == "head")
    head["params"]["out_features"] = 2
    result = train_graph(
        GraphTrainingParams(
            package=package,
            dataset_path=out["output_path"],
            output_dir=str(tmp_path / "model"),
            batch_size=8,
            num_epochs=4,
            learning_rate=3e-3,
        )
    )
    assert result["data_kind"] == "image_folder" and result["task"] == "classification"
    assert result["classes"] == ["blue", "red"]
    assert result["metrics"]["val_accuracy"] >= 0.8
    spec = json.loads((tmp_path / "model" / "spec.json").read_text())
    assert spec["video"] == {"frames_per_clip": FRAMES, "frame_size": SIDE} and "groups" not in spec


def test_the_split_holds_out_whole_clips() -> None:
    groups = [f"{c}/clip{i}" for c in ("blue", "red") for i in range(4) for _ in range(FRAMES)]
    val, train = split_indices(len(groups), 0.25, seed=42, groups=groups)
    held = {groups[i] for i in val}
    assert len(held) == 2 and not held & {groups[i] for i in train}  # 2 of 8 clips, every frame on one side
    assert len(val) == 2 * FRAMES and len(val) + len(train) == len(groups)
    assert (split_indices(len(groups), 0.25, 42, groups)[0] == val).all()  # evaluation repeats it


def test_frames_are_grouped_by_clip_only_in_a_video_frame_folder(tmp_path: Path) -> None:
    files = ["red/clip0_f0.png", "red/clip0_f1.png", "red/sub__clip1_f0.png", "blue/clip0_f10.png"]
    assert frame_groups(tmp_path, files) == []  # no video.json: plain images
    (tmp_path / "video.json").write_text("{}")
    assert frame_groups(tmp_path, files) == ["red/clip0", "red/clip0", "red/sub__clip1", "blue/clip0"]


def test_a_frame_model_is_evaluated_on_held_out_clips_and_served_per_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from model_studio.test_graph_model_stages import _server

    from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model
    from backend.core.engines.ml.serving.deploy import build_context

    test_featurized_frames_train_an_image_graph(tmp_path)
    model, frames = tmp_path / "model", tmp_path / "frames"
    report = evaluate_graph_model(str(model), str(frames))
    # 8 clips, validation_split 0.2: one clip held out whole, so the leakage check finds no training frame twin.
    assert report["split"] == "validation" and report["metrics"]["evaluated_samples"] == FRAMES

    client = _server(build_context(str(model), tmp_path / "ctx"), monkeypatch)
    assert client.get("/info").json()["video"]["frames_per_clip"] == FRAMES
    clips = [
        [base64.b64encode(f.read_bytes()).decode() for f in sorted((frames / name).glob("clip0_f*.png"))]
        for name in ("red", "blue")
    ]
    preds = client.post("/predict", json={"clips": clips, "top_k": 2}).json()["predictions"]
    assert [p["label"] for p in preds] == ["red", "blue"] and len(preds[0]["top"]) == 2
    assert abs(sum(t["score"] for t in preds[0]["top"]) - 1.0) < 1e-4  # the mean of the frames' probabilities
    assert client.post("/predict", json={"clips": [[]]}).status_code == 400
    assert client.post("/predict", json={"clips": clips * 5}).status_code == 400  # over MAX_IMAGES frames


@pytest.mark.asyncio
async def test_featurize_handler_samples_video_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.common.job_models import FeaturizeJob
    from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
    from backend.core.features.stages.featurize import FeaturizeHandler
    from backend.core.pipeline.engine.handlers import base_handler
    from backend.core.platform.config import settings

    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", tmp_path)
    monkeypatch.setattr(base_handler.manager, "broadcast_to_all_clients", AsyncMock())
    monkeypatch.setattr(base_handler.manager, "notify_job_update", AsyncMock())
    config = FeaturizeConfig(modality="video", dataset_path=str(_videos(tmp_path / "v", 1)), frames_per_clip=3)
    job = FeaturizeJob(config=config)
    result = await FeaturizeHandler().execute(job)
    assert Path(result["output_path"]).is_dir() and result["dataset_path"] == result["output_path"]
    assert job.status.value == "completed" and result["summary"] == "6 frames from 2 clips in 2 classes"


def test_video_is_registered_for_classification_on_graphs() -> None:
    from backend.core.engines.ml.backends import backend_for
    from backend.core.engines.ml.modalities import get_modality
    from backend.core.engines.ml.tasks import check_task
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    video = get_modality("video")
    assert video.available and video.require("featurize") is not None
    check_task("video", "classification")
    assert backend_for("video", "classification").name == "torch-graph"
    stage = next(s for s in stage_catalog() if s["id"] == "featurize")
    for key in ("frames_per_clip", "frame_size"):
        field = next(f for f in stage["fields"] if f["key"] == key)
        assert field["showWhen"] == {"modality": ["video"]}


# ---- a temporal model: classes told apart only by motion ------------------------------------------------------------


def _moving_square_frames(root: Path, clips_per_class: int = 12, frames: int = FRAMES, side: int = SIDE) -> Path:
    """Featurized video frames (``<class>/<clip>_f<k>.png`` and ``video.json``) of a bright square that moves right
    or left: any single frame of one class could come from the other, so only a model that sees time tells them apart."""
    from PIL import Image

    rng = np.random.default_rng(0)
    for label, step in (("right", 1), ("left", -1)):
        (root / label).mkdir(parents=True)
        for c in range(clips_per_class):
            y0, x0 = int(rng.integers(0, side - 4)), int(rng.integers(4, side - 8))
            for k in range(frames):
                arr = rng.integers(0, 40, size=(side, side, 3)).astype(np.uint8)
                x = x0 + step * (k // 2)
                arr[y0 : y0 + 4, x : x + 4] = 255
                Image.fromarray(arr).save(root / label / f"clip{c}_f{k}.png")
    (root / "video.json").write_text(json.dumps({"frames_per_clip": frames, "frame_size": side}))
    return root


def _clip_package(t: int = FRAMES, side: int = SIDE) -> dict:
    from backend.core.engines.model_studio.templates import get_template

    template = get_template("small_3d_cnn")
    assert template is not None
    package = copy.deepcopy(template["package"])
    package["definitions"]["Model"]["inputs"][0]["type"]["shape"] = ["B", 3, t, side, side]
    return package


def test_clips_are_read_as_frame_stacks_in_frame_order(tmp_path: Path) -> None:
    from backend.core.engines.ml.modalities.image.data import load_clips

    root = _moving_square_frames(tmp_path / "frames", clips_per_class=2)
    x, y, spec = load_clips(root, (3, 4, SIDE, SIDE))  # 4 of the 8 frames: 0, 2, 5, 7
    assert x.shape == (4, 3, 4, SIDE, SIDE) and sorted(y.tolist()) == [0, 0, 1, 1]
    assert spec.kind == "video_clips" and spec.image_size == [3, 4, SIDE, SIDE] and spec.classes == ["left", "right"]
    bright = x[y.tolist().index(1), 0].reshape(4, -1).argmax(axis=1) % SIDE  # the square's column, frame by frame
    assert (np.diff(bright) >= 0).all() and bright[-1] > bright[0]  # it moves right: frames in order, f2 before f10
    with pytest.raises(DataError, match="not a featurized video folder"):
        load_clips(tmp_path, (3, 4, SIDE, SIDE))


def test_a_3d_cnn_learns_motion_and_serves_clips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from model_studio.test_graph_model_stages import _server

    from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model
    from backend.core.engines.ml.serving.deploy import build_context
    from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph

    frames = _moving_square_frames(tmp_path / "frames")
    package = _clip_package()
    head = next(n for n in package["definitions"]["Model"]["nodes"] if n["id"] == "head")
    assert head["params"]["out_features"] == 2
    result = train_graph(
        GraphTrainingParams(
            package=package,
            dataset_path=str(frames),
            output_dir=str(tmp_path / "model"),
            batch_size=4,
            num_epochs=15,
            learning_rate=3e-3,
            validation_split=0.25,
            early_stopping_patience=0,
        )
    )
    assert result["data_kind"] == "video_clips" and result["classes"] == ["left", "right"]
    assert result["metrics"]["val_accuracy"] >= 0.8  # 6 held-out clips; a frame model sits at chance here

    report = evaluate_graph_model(str(tmp_path / "model"), str(frames))
    assert report["split"] == "validation" and report["metrics"]["evaluated_samples"] == 6
    assert report["sample_unit"] == "clips"

    client = _server(build_context(str(tmp_path / "model"), tmp_path / "ctx"), monkeypatch)
    assert client.get("/info").json()["input"] == "video_clips"
    clips = [
        [base64.b64encode(f.read_bytes()).decode() for f in sorted((frames / name).glob("clip0_f*.png"))]
        for name in ("left", "right")
    ]
    preds = client.post("/predict", json={"clips": clips}).json()["predictions"]
    assert [p["label"] for p in preds] == ["left", "right"]
    assert client.post("/predict", json={"clips": [clips[0][:3]]}).status_code == 200  # short clips repeat frames
    refused = client.post("/predict", json={"images": clips[0][:1]})
    assert refused.status_code == 400 and "'clips'" in refused.json()["detail"]


def test_a_generator_reads_videos_and_their_sampled_frames_alike(tmp_path: Path) -> None:
    from modelwright_video.data_balls import moving_balls_zip

    with zipfile.ZipFile(io.BytesIO(moving_balls_zip()[1])) as archive:
        archive.extractall(tmp_path)
    [videos] = [d for d in tmp_path.iterdir() if d.is_dir()]
    sample_frames(str(videos), tmp_path / "frames", frames_per_clip=4, frame_size=32)
    clips = load_clip_pixels(videos, (3, 4, 32, 32))
    frames = load_clip_pixels(tmp_path / "frames", (3, 4, 32, 32))
    assert clips.shape == frames.shape and clips.shape[1:] == (3, 4, 32, 32)
    assert np.abs(clips - frames).mean() < 0.02  # the frames were resized once more on the way
