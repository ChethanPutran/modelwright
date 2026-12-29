"""The "Import LeRobot dataset" stage: a dataset in the LeRobot format, from a folder, as demonstrations.

LeRobot datasets (versions 2.0, 2.1 and 3.0 of its format) keep a description in ``meta/info.json``, the steps in
Parquet files (``observation.state``, ``action``, ``episode_index``, ``task_index``, ``timestamp``, ...) and camera
pictures either as MP4 videos or as pictures inside the Parquet files. This stage reads the folder as it is on disk
(download one first, for example with ``huggingface-cli download --repo-type dataset``); it makes no network calls.
Pictures are scaled to a square of ``image_size`` pixels, and every ``every_nth`` step is kept.
"""

from __future__ import annotations

import io
import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from backend.core.engines.datasets.demonstrations import KIND, DemoMeta, DemoWriter, read_episode
from backend.core.engines.datasets.episode_sets import save_as_dataset
from backend.core.engines.ml.runtime.hooks import TrainingStopped
from backend.core.pipeline.engine.artifact_resolver import check_input_path
from backend.core.pipeline.engine.plugin_stages import PluginStage, StageContext

SUPPORTED = ("v2.0", "v2.1", "v3.0")
STATE, ACTION, REWARD = "observation.state", "action", "next.reward"
CAMERA_TYPES = ("video", "image")


class LeRobotError(ValueError):
    """A folder that is not a LeRobot dataset this stage reads."""


class ImportLeRobotSettings(BaseModel):
    path: str = Field("", max_length=1000, description="the dataset's folder (with meta/info.json)")
    max_episodes: int = Field(50, ge=1, le=10_000)
    cameras: str = Field("", max_length=500, description="comma-separated camera keys; empty: all")
    image_size: int = Field(64, ge=16, le=256)
    every_nth: int = Field(1, ge=1, le=100)
    save_as: str = Field("", max_length=100, description="keep the episodes as a dataset of this name; empty: no")


@dataclass
class Episode:
    index: int
    task: str
    length: int
    location: dict[str, Any]  # where its rows and videos are, by format version


class LeRobotDataset:
    """A LeRobot dataset folder, read lazily episode by episode."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        info_path = self.root / "meta" / "info.json"
        if not info_path.is_file():
            raise LeRobotError(f"{root} holds no meta/info.json: it is not a LeRobot dataset")
        self.info = json.loads(info_path.read_text(encoding="utf-8"))
        self.version = str(self.info.get("codebase_version", ""))
        if self.version not in SUPPORTED:
            raise LeRobotError(f"LeRobot format {self.version or 'unknown'} is not supported ({', '.join(SUPPORTED)})")
        self.features: dict[str, Any] = self.info.get("features", {})
        if ACTION not in self.features:
            raise LeRobotError("the dataset has no 'action' feature")
        self.fps = float(self.info.get("fps", 10))
        self.cameras = [k for k, f in self.features.items() if f.get("dtype") in CAMERA_TYPES]
        self.episodes = self._episodes()
        self._cache: dict[Path, Any] = {}

    def _inside(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise LeRobotError(f"{relative!r} points outside the dataset")
        return path

    def _episodes(self) -> list[Episode]:
        if self.version == "v3.0":
            import pyarrow.parquet as pq

            files = sorted((self.root / "meta" / "episodes").rglob("*.parquet"))
            if not files:
                raise LeRobotError("meta/episodes holds no Parquet files")
            rows = [r for f in files for r in pq.read_table(f).to_pylist()]
            return [Episode(int(r["episode_index"]), _first(r.get("tasks")), int(r["length"]), r) for r in rows]
        lines = (self.root / "meta" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        return [Episode(int(r["episode_index"]), _first(r.get("tasks")), int(r["length"]), r) for r in rows]

    def _table(self, path: Path) -> Any:
        import pyarrow.parquet as pq

        if path not in self._cache:
            self._cache = {path: pq.read_table(path)}  # one file at a time: v3 files hold many episodes
        return self._cache[path]

    def rows(self, episode: Episode) -> list[dict[str, Any]]:
        chunk = episode.index // int(self.info.get("chunks_size", 1000))
        if self.version == "v3.0":
            loc = episode.location
            path = self._inside(self.info["data_path"].format(chunk_index=loc["data/chunk_index"],
                                                              file_index=loc["data/file_index"]))  # fmt: skip
        else:
            path = self._inside(self.info["data_path"].format(episode_chunk=chunk, episode_index=episode.index))
        table = self._table(path)
        rows = [r for r in table.to_pylist() if int(r["episode_index"]) == episode.index]
        return sorted(rows, key=lambda r: int(r.get("frame_index", 0)))

    def video_frames(self, episode: Episode, camera: str, count: int) -> list[np.ndarray]:
        chunk = episode.index // int(self.info.get("chunks_size", 1000))
        start = 0.0
        if self.version == "v3.0":
            loc = episode.location
            relative = self.info["video_path"].format(video_key=camera, chunk_index=loc[f"videos/{camera}/chunk_index"],
                                                      file_index=loc[f"videos/{camera}/file_index"])  # fmt: skip
            start = float(loc.get(f"videos/{camera}/from_timestamp", 0.0))
        else:
            relative = self.info["video_path"].format(
                episode_chunk=chunk, video_key=camera, episode_index=episode.index
            )
        return _decode(self._inside(relative), start, count, self.fps)


def _first(tasks: Any) -> str:
    if isinstance(tasks, list) and tasks:
        return str(tasks[0])
    return str(tasks or "")


def _decode(path: Path, start: float, count: int, fps: float) -> list[np.ndarray]:
    """``count`` frames from ``start`` seconds on, one per 1/fps, as RGB arrays."""
    import av

    wanted = [start + i / fps for i in range(count)]
    frames: list[np.ndarray] = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            when = float(frame.pts * stream.time_base) if frame.pts is not None else len(frames) / fps
            while len(frames) < count and when >= wanted[len(frames)] - 0.5 / fps:
                frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) >= count:
                break
    if len(frames) < count:  # a video shorter than its episode: repeat its last frame
        if not frames:
            raise LeRobotError(f"{path.name} has no frames")
        frames += [frames[-1]] * (count - len(frames))
    return frames


def _picture(value: Any) -> np.ndarray:
    """A picture stored in the Parquet file (a struct with ``bytes``) as an RGB array."""
    data = value.get("bytes") if isinstance(value, dict) else value
    if not isinstance(data, bytes | bytearray):
        raise LeRobotError("a picture column holds no picture bytes")
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def _square(picture: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(Image.fromarray(picture).resize((size, size), Image.Resampling.BILINEAR))


def episodes_of(dataset: LeRobotDataset, config: ImportLeRobotSettings, cameras: list[str]) -> Iterator[dict[str, Any]]:
    for episode in dataset.episodes[: config.max_episodes]:
        rows = dataset.rows(episode)
        if not rows:
            raise LeRobotError(f"episode {episode.index} has no rows")
        keep = list(range(0, len(rows), config.every_nth))
        state = np.asarray([rows[i].get(STATE) or [] for i in keep], dtype=np.float32).reshape(len(keep), -1)
        action = np.asarray([rows[i][ACTION] for i in keep], dtype=np.float32).reshape(len(keep), -1)
        reward = np.asarray([rows[i].get(REWARD) or 0.0 for i in keep], dtype=np.float32).reshape(-1)
        images = {}
        for camera in cameras:
            if dataset.features[camera]["dtype"] == "video":
                frames = dataset.video_frames(episode, camera, len(rows))
                pictures = [frames[i] for i in keep]
            else:
                pictures = [_picture(rows[i][camera]) for i in keep]
            images[camera] = np.stack([_square(p, config.image_size) for p in pictures])
        yield {"episode": episode, "state": state, "action": action, "reward": reward, "images": images}


def import_lerobot(config: ImportLeRobotSettings, context: StageContext) -> dict[str, Any]:
    if not config.path:
        raise ValueError("give the folder of a LeRobot dataset (the one holding meta/info.json)")
    check_input_path(config.path, "path")
    dataset = LeRobotDataset(Path(config.path).expanduser())
    wanted = [c.strip() for c in config.cameras.split(",") if c.strip()]
    missing = [c for c in wanted if c not in dataset.cameras]
    if missing:
        raise LeRobotError(f"no camera {', '.join(missing)}; the dataset has {', '.join(dataset.cameras) or 'none'}")
    cameras = wanted or dataset.cameras
    action_feature = dataset.features[ACTION]
    action_names = _names(action_feature)
    state_names = _names(dataset.features.get(STATE, {}))
    meta = DemoMeta(
        robot=str(dataset.info.get("robot_type") or "unknown"),
        source=f"lerobot:{dataset.root.name}",
        fps=dataset.fps / config.every_nth,
        cameras={c: [config.image_size, config.image_size] for c in cameras},
        state_names=state_names,
        action={
            "kind": "continuous",
            "size": int(np.prod(action_feature.get("shape", [len(action_names)]))),
            "low": None,
            "high": None,
            "names": action_names,
        },
    )
    folder = context.output_dir / KIND
    writer = DemoWriter(folder, meta)
    total = min(config.max_episodes, len(dataset.episodes))
    for n, item in enumerate(episodes_of(dataset, config, cameras), start=1):
        while (state := context.hooks.control()) == "paused":
            time.sleep(0.5)
        if state == "stopped":
            raise TrainingStopped("stopped while importing a LeRobot dataset")
        writer.add(item["episode"].task, item["state"], item["action"], item["images"], item["reward"])
        context.hooks.report(100 * n / total, f"Episode {n} of {total}", {})
    writer.close()
    first = _first_pictures(meta, folder, context.output_dir, cameras)
    return {
        "artifacts": {KIND: str(folder)},
        "summary": f"{len(meta.episodes)} episodes from LeRobot {dataset.version} dataset {dataset.root.name} "
        f"({meta.robot}), cameras {', '.join(cameras) or 'none'}",
        "metrics": {
            "episodes": len(meta.episodes),
            "steps": sum(e.length for e in meta.episodes),
            "tasks": len({e.instruction for e in meta.episodes}),
        },
        "views": [
            *(
                [{"viewer": "image_grid", "title": "First picture of each camera", "files": first, "captions": cameras}]
                if first
                else []
            ),
            {
                "viewer": "table",
                "title": "Episodes",
                "columns": ["episode", "task", "steps"],
                "rows": [[e.episode + 1, e.instruction, e.length] for e in meta.episodes[:100]],
            },
        ],
        **save_as_dataset(folder, config.save_as, context.project_id, context.execution_id, "Import LeRobot dataset"),
    }


def _names(feature: dict[str, Any]) -> list[str]:
    names = feature.get("names")
    if isinstance(names, dict):  # {"motors": [...]} in some datasets
        names = next(iter(names.values()), None)
    if isinstance(names, list) and all(isinstance(n, str) for n in names):
        return names
    size = int(np.prod(feature.get("shape", [0]))) if feature else 0
    return [f"value_{i + 1}" for i in range(size)]


def _first_pictures(meta: DemoMeta, folder: Path, out_dir: Path, cameras: list[str]) -> list[str]:
    if not meta.episodes or not cameras:
        return []
    data = read_episode(folder, meta.episodes[0])
    files = []
    for camera in cameras:
        name = f"first/{camera.replace('/', '_')}.png"
        (out_dir / "first").mkdir(parents=True, exist_ok=True)
        Image.fromarray(data[f"image.{camera}"][0]).save(out_dir / name)
        files.append(name)
    return files


def stage() -> PluginStage:
    fields = [
        {"key": "path", "label": "Dataset folder", "type": "text", "required": True,
         "helperText": "The folder that holds meta/info.json (LeRobot format 2.0, 2.1 or 3.0)"},
        {"key": "max_episodes", "label": "Most episodes", "type": "number", "min": 1, "max": 10000, "default": 50},
        {"key": "save_as", "label": "Save as dataset", "type": "text", "default": "",
         "helperText": "A name keeps the episodes on the Datasets screen; empty keeps them with the run only"},
    ]  # fmt: skip
    advanced = [
        {"key": "cameras", "label": "Cameras", "type": "text", "default": "",
         "helperText": "Comma-separated camera keys, such as observation.images.top; empty: all"},
        {"key": "image_size", "label": "Picture size (pixels)", "type": "number", "min": 16, "max": 256, "default": 64},
        {"key": "every_nth", "label": "Keep every nth step", "type": "number", "min": 1, "max": 100, "default": 1},
    ]  # fmt: skip
    return PluginStage(
        id="import_lerobot",
        name="Import LeRobot dataset",
        config=ImportLeRobotSettings,
        run=import_lerobot,
        fields=fields,
        advanced_fields=advanced,
        produces=[KIND],
        color="#7c3aed",
        icon="plugins",
    )
