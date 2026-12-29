"""The ``modelwright-robotics`` plugin, first part: the block pusher arm, demonstrations recorded in simulation, and
LeRobot datasets (formats 2.1 and 3.0, pictures as videos or inside the Parquet files) imported as demonstrations."""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from first_party_plugins import registered
from PIL import Image

from backend.core.engines.ml.environments import ENVIRONMENTS, make_environment
from backend.core.engines.ml.runtime.hooks import RunHooks, TrainingStopped
from backend.core.pipeline.engine.artifact_resolver import ArtifactResolutionError
from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGES, StageContext
from backend.core.pipeline.engine.stage_catalog import stage_catalog
from backend.core.pipeline.engine.viewers import check_views
from backend.core.platform.config import settings


@pytest.fixture(autouse=True)
def plugin() -> Iterator[Any]:
    with registered("modelwright-robotics") as module:
        yield module


def _run(stage_id: str, out: Path, settings_: dict[str, Any], control: Any = lambda: None) -> dict[str, Any]:
    stage = PLUGIN_STAGES.get(stage_id)
    hooks = RunHooks(control=control)
    result: dict[str, Any] = stage.run(stage.config.model_validate(settings_), StageContext(out, hooks, "default"))
    return result


def _play(options: dict[str, Any], seeds: range) -> list[bool]:
    wins = []
    for seed in seeds:
        env: Any = make_environment("block_pusher", options)
        observation, _ = env.reset(seed=seed)
        done = False
        for _ in range(ENVIRONMENTS.get("block_pusher").max_episode_steps):
            observation, _, done, _, _ = env.step(env.scripted_action(observation))
            if done:
                break
        wins.append(done)
    return wins


@pytest.mark.parametrize("variation", [0.0, 1.0])
def test_the_scripted_arm_pushes_the_named_block_onto_the_circle(variation: float) -> None:
    assert all(_play({"variation": variation}, range(25)))


def test_the_pusher_follows_its_instruction_and_its_cameras_see_what_evaluation_varies() -> None:
    from modelwright_robotics.envs.pusher import NEW_PHRASES, TRAIN_PHRASES, BlockPusher, PusherOptions

    env = BlockPusher(PusherOptions())
    observation, info = env.reset(seed=1)
    wanted = env.wanted
    assert wanted in info["instruction"] and observation[10:] == [float(wanted == "red"), float(wanted == "blue")]
    assert any(p.format(c=wanted) == env.instruction for p in TRAIN_PHRASES)
    top, wrist = env.camera("top", 48), env.camera("wrist", 48)
    assert top.shape == wrist.shape == (48, 48, 3) and not np.array_equal(top, wrist)
    lit = BlockPusher(PusherOptions(lighting=1.0, new_phrasings=True))
    lit.reset(seed=1)
    assert not np.array_equal(lit.camera("top", 48), top), "the light changed"
    assert any(p.format(c=lit.wanted) == lit.instruction for p in NEW_PHRASES)
    other = BlockPusher(PusherOptions())
    other.reset(seed=1)
    assert other.instruction == env.instruction and np.array_equal(other.camera("top", 48), top), "a seed repeats"
    with pytest.raises(ValueError, match="No camera"):
        env.camera("side")


def test_recorded_demonstrations_hold_every_step_with_its_pictures(tmp_path: Path) -> None:
    from backend.core.engines.datasets.demonstrations import read_episode, read_meta

    result = _run("record_demonstrations", tmp_path, {"episodes": 3, "image_size": 32, "lighting": 0.5})
    folder = Path(result["artifacts"]["demonstrations"])
    meta = read_meta(folder)
    assert result["metrics"]["success_rate"] == 1.0 and meta.cameras == {"top": [32, 32], "wrist": [32, 32]}
    assert meta.source == "simulation:block_pusher" and meta.options["lighting"] == 0.5
    data = read_episode(folder, meta.episodes[0])
    steps = meta.episodes[0].length
    assert data["state"].shape == (steps, 12) and data["action"].shape == (steps, 2)
    assert data["image.top"].shape == (steps, 32, 32, 3) and data["image.wrist"].dtype == np.uint8
    assert data["reward"][-1] > 1.0, "the last step puts the block on the circle"
    views = check_views(result["views"], tmp_path)
    assert [v["viewer"] for v in views] == ["image_grid", "table", "episode"]


def test_recording_stops_when_asked_and_needs_a_robot(tmp_path: Path) -> None:
    with pytest.raises(TrainingStopped):
        _run("record_demonstrations", tmp_path, {"episodes": 2}, control=lambda: "stopped")
    entry = next(s for s in stage_catalog() if s["id"] == "record_demonstrations")
    robots = next(f for f in entry["fields"] if f["key"] == "environment")["options"]
    assert [o["value"] for o in robots] == ["block_pusher"]


# -- LeRobot -----------------------------------------------------------------------------------------------------------

FPS, STEPS, EPISODES = 10, 6, 2
COLOURS = [(200, 30, 30), (30, 200, 30), (30, 30, 200), (220, 220, 30), (30, 200, 200), (200, 30, 200)]


def _frame(i: int, size: int = 32) -> Image.Image:
    return Image.new("RGB", (size, size), COLOURS[i % len(COLOURS)])


def _features(camera_type: str) -> dict[str, Any]:
    return {
        "observation.state": {"dtype": "float32", "shape": [3], "names": ["a", "b", "c"]},
        "action": {"dtype": "float32", "shape": [2], "names": {"motors": ["left", "right"]}},
        "observation.images.top": {"dtype": camera_type, "shape": [32, 32, 3]},
        "timestamp": {"dtype": "float32", "shape": [1]},
    }


def _rows(episode: int, start: int, with_pictures: bool) -> list[dict[str, Any]]:
    rows = []
    for t in range(STEPS):
        row = {"observation.state": [float(episode), float(t), 0.5], "action": [float(t), -float(t)],
               "timestamp": t / FPS, "frame_index": t, "episode_index": episode, "index": start + t,
               "task_index": episode}  # fmt: skip
        if with_pictures:
            buffer = io.BytesIO()
            _frame(t).save(buffer, format="PNG")
            row["observation.images.top"] = {"bytes": buffer.getvalue(), "path": None}
        rows.append(row)
    return rows


def _video(path: Path, offset: int, count: int) -> None:
    from backend.core.features.samples.mp4 import encode_mp4

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_mp4([_frame(offset + i) for i in range(count)], 400_000, rate=FPS))


def _lerobot_v21(root: Path, camera_type: str) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (root / "meta").mkdir(parents=True)
    info = {"codebase_version": "v2.1", "robot_type": "so100", "fps": FPS, "chunks_size": 1000,
            "total_episodes": EPISODES, "features": _features(camera_type),
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"}  # fmt: skip
    (root / "meta" / "info.json").write_text(json.dumps(info))
    lines = [json.dumps({"episode_index": e, "tasks": [f"task {e}"], "length": STEPS}) for e in range(EPISODES)]
    (root / "meta" / "episodes.jsonl").write_text("\n".join(lines))
    for e in range(EPISODES):
        path = root / f"data/chunk-000/episode_{e:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(_rows(e, e * STEPS, camera_type == "image")), path)
        if camera_type == "video":
            _video(root / f"videos/chunk-000/observation.images.top/episode_{e:06d}.mp4", 0, STEPS)


def _lerobot_v30(root: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    info = {"codebase_version": "v3.0", "robot_type": "koch", "fps": FPS, "chunks_size": 1000,
            "total_episodes": EPISODES, "features": _features("video"),
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}  # fmt: skip
    (root / "meta" / "info.json").write_text(json.dumps(info))
    episodes = [{"episode_index": e, "tasks": [f"task {e}"], "length": STEPS, "data/chunk_index": 0,
                 "data/file_index": 0, "videos/observation.images.top/chunk_index": 0,
                 "videos/observation.images.top/file_index": 0,
                 "videos/observation.images.top/from_timestamp": e * STEPS / FPS,
                 "videos/observation.images.top/to_timestamp": (e + 1) * STEPS / FPS} for e in range(EPISODES)]  # fmt: skip
    pq.write_table(pa.Table.from_pylist(episodes), root / "meta/episodes/chunk-000/file-000.parquet")
    rows = [r for e in range(EPISODES) for r in _rows(e, e * STEPS, False)]
    (root / "data/chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), root / "data/chunk-000/file-000.parquet")
    _video(
        root / "videos/observation.images.top/chunk-000/file-000.mp4", 0, EPISODES * STEPS
    )  # both, one after another


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "INPUT_PATH_ROOTS", [str(tmp_path / "datasets")])
    monkeypatch.setattr(settings, "INPUT_PATH_CHECK", True)
    return tmp_path / "datasets"


@pytest.mark.parametrize(("make", "camera"), [("v21", "video"), ("v21", "image"), ("v30", "video")])
def test_a_lerobot_dataset_imports_as_demonstrations(tmp_path: Path, roots: Path, make: str, camera: str) -> None:
    from backend.core.engines.datasets.demonstrations import read_episode, read_meta

    root = roots / f"{make}-{camera}"
    _lerobot_v21(root, camera) if make == "v21" else _lerobot_v30(root)
    result = _run("import_lerobot", tmp_path / "out", {"path": str(root), "image_size": 16})
    meta = read_meta(Path(result["artifacts"]["demonstrations"]))
    assert meta.robot in {"so100", "koch"} and meta.cameras == {"observation.images.top": [16, 16]}
    assert meta.state_names == ["a", "b", "c"] and meta.action["names"] == ["left", "right"]
    assert [e.instruction for e in meta.episodes] == ["task 0", "task 1"]
    second = read_episode(Path(result["artifacts"]["demonstrations"]), meta.episodes[1])
    assert second["state"][:, 0].tolist() == [1.0] * STEPS and second["action"][:, 0].tolist() == list(range(STEPS))
    pictures = second["image.observation.images.top"]
    assert pictures.shape == (STEPS, 16, 16, 3)
    # Each step's picture is its own frame (the colours cycle), also for the second episode of a shared v3 video.
    offset = STEPS if make == "v30" else 0
    expected = np.array([COLOURS[(offset + t) % len(COLOURS)] for t in range(STEPS)], dtype=float)
    assert np.abs(pictures.reshape(STEPS, -1, 3).mean(1) - expected).max() < 40
    check_views(result["views"], tmp_path / "out")


def test_lerobot_import_refuses_what_it_cannot_read(tmp_path: Path, roots: Path) -> None:
    root = roots / "old"
    root.mkdir(parents=True)
    with pytest.raises(ValueError, match="not a LeRobot dataset"):
        _run("import_lerobot", tmp_path / "a", {"path": str(root)})
    (root / "meta").mkdir()
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v1.6", "features": {}}))
    with pytest.raises(ValueError, match=r"v1\.6 is not supported"):
        _run("import_lerobot", tmp_path / "b", {"path": str(root)})
    _lerobot_v21(roots / "ok", "image")
    with pytest.raises(ValueError, match=r"no camera observation\.images\.side"):
        _run("import_lerobot", tmp_path / "c", {"path": str(roots / "ok"), "cameras": "observation.images.side"})
    outside = tmp_path / "elsewhere"
    _lerobot_v21(outside, "image")
    with pytest.raises(ArtifactResolutionError, match="outside the folders steps may read"):
        _run("import_lerobot", tmp_path / "d", {"path": str(outside)})
