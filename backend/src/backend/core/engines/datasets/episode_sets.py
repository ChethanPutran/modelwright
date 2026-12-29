"""One view of the datasets of recorded episodes, whatever their layout: ``episodes`` (``episode_steps.py``, one line per
step) and ``demonstrations`` (``demonstrations.py``, arrays with camera pictures and an instruction).

The Dataset Explorer lists the episodes, replays one and charts returns and lengths from here, and the stages that
record or import episodes keep them as a dataset with ``save_as_dataset``. The files may be an upload, so nothing in
them is trusted: metadata is validated, arrays are read row by row without pickle, and paths stay in the folder.
"""

from __future__ import annotations

import hashlib
import io
import shutil
import zipfile
from collections.abc import Callable
from itertools import islice
from pathlib import Path
from typing import IO, Any

import numpy as np

from backend.core.engines.datasets import demonstrations, episode_steps
from backend.core.engines.datasets.store import DatasetError, default_dataset_store

KINDS = {episode_steps.KIND, demonstrations.KIND}
MAX_REPLAY_STEPS = 2000  # steps of one episode shown at most
MAX_OBSERVATION_VALUES = 32  # numbers of an observation shown per step
MAX_ROW_BYTES = 64 * 2**20  # one row of an array: a camera picture of up to about 4600 x 4600 pixels
_SKIP_BYTES = 2**20


def _guard[T](read: Callable[[], T]) -> T:
    """``read``, with everything a damaged file raises as DatasetError."""
    try:
        return read()
    except DatasetError:
        raise
    except (ValueError, KeyError, TypeError, OSError, EOFError, zipfile.BadZipFile) as exc:
        raise DatasetError(f"The episodes cannot be read: {exc}") from exc


# ---------------------------------------------------------------- arrays of an .npz file


def _skip(handle: IO[bytes], count: int) -> None:
    while count > 0:
        chunk = handle.read(min(count, _SKIP_BYTES))
        if not chunk:
            raise ValueError("an array is shorter than it says")
        count -= len(chunk)


def read_rows(file: Path, name: str, start: int, count: int) -> np.ndarray:
    """Rows ``start`` to ``start + count`` of the array ``name`` in an ``.npz`` file, without reading the others."""
    with zipfile.ZipFile(file) as archive, archive.open(f"{name}.npy") as handle:
        version = np.lib.format.read_magic(handle)
        read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read_header(handle)
        if dtype.hasobject or not shape or (fortran and len(shape) > 1):
            raise ValueError(f"the array {name!r} is not a plain array of rows")
        row = int(np.prod(shape[1:], dtype=object)) * dtype.itemsize
        if row > MAX_ROW_BYTES:
            raise ValueError(f"a row of the array {name!r} is too large to show")
        rows = max(0, min(count, shape[0] - start))
        _skip(handle, start * row if rows else 0)
        data = handle.read(rows * row)
        if len(data) != rows * row:
            raise ValueError("an array is shorter than it says")
        return np.frombuffer(data, dtype=dtype).reshape((rows, *shape[1:]))


# ---------------------------------------------------------------- the two layouts


def overview(meta: dict[str, Any]) -> dict[str, Any]:
    """What was recorded and by whom, with one summary per episode. ``total_return`` of a demonstration is not in its
    description: ``with_returns`` reads it."""
    folder = Path(meta["path"])
    if meta.get("kind") == demonstrations.KIND:
        demo = _guard(lambda: demonstrations.read_meta(folder))
        return {
            "environment": demo.robot,
            "source": demo.source,
            "cameras": list(demo.cameras),
            "episodes": [
                {"episode": e.episode, "length": e.length, "total_return": None, "finished": e.success,
                 "instruction": e.instruction or None}
                for e in demo.episodes
            ],
        }  # fmt: skip
    steps = _guard(lambda: episode_steps.read_meta(folder))
    return {
        "environment": steps.environment,
        "source": f"{steps.policy} policy",
        "cameras": [],
        "episodes": [
            {"episode": e.episode, "length": e.length, "total_return": e.total_return, "finished": e.finished,
             "instruction": None}
            for e in steps.episodes
        ],
    }  # fmt: skip


def with_returns(meta: dict[str, Any], episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The summaries with the returns demonstrations keep in their files; None when an episode has no rewards."""
    if meta.get("kind") != demonstrations.KIND:
        return episodes
    folder = Path(meta["path"])
    demo = _guard(lambda: demonstrations.read_meta(folder))
    files = {e.episode: e for e in demo.episodes}

    def total(number: int) -> float | None:
        entry = files[number]
        rewards = read_rows(demonstrations.episode_file(folder, entry), "reward", 0, entry.length)
        return round(float(rewards.sum()), 6) if rewards.any() else None

    totals = _guard(lambda: [total(e["episode"]) for e in episodes])
    return [{**e, "total_return": t} for e, t in zip(episodes, totals, strict=True)]


def _numbers(value: Any) -> list[float]:
    """The first numbers of an observation; [] when it is not made of numbers."""
    try:
        return [round(float(v), 4) for v in np.asarray(value, dtype=float).ravel()[:MAX_OBSERVATION_VALUES]]
    except (TypeError, ValueError):
        return []


def _action(value: Any) -> str | float | list[float]:
    if isinstance(value, list):
        return [float(v) for v in np.asarray(value, dtype=float).ravel()]
    return value if isinstance(value, str) else float(value)


def replay(meta: dict[str, Any], number: int) -> dict[str, Any]:
    """One episode: its summary and at most ``MAX_REPLAY_STEPS`` steps (``has_frame``: ``frame`` draws the step)."""
    found = next((e for e in overview(meta)["episodes"] if e["episode"] == number), None)
    if found is None:
        raise DatasetError(f"The dataset has no episode {number}")
    summary = with_returns(meta, [found])[0]
    folder = Path(meta["path"])
    if meta["kind"] == demonstrations.KIND:
        steps = _guard(lambda: _demonstration_steps(folder, number))
    else:
        steps = _guard(lambda: _recorded_steps(folder, number))
    return {**summary, "steps": steps}


def _demonstration_steps(folder: Path, number: int) -> list[dict[str, Any]]:
    demo = demonstrations.read_meta(folder)
    entry = next(e for e in demo.episodes if e.episode == number)
    file = demonstrations.episode_file(folder, entry)
    count = min(entry.length, MAX_REPLAY_STEPS)
    state, action, reward = (read_rows(file, name, 0, count) for name in ("state", "action", "reward"))
    return [
        {"action": _action(a.tolist()), "reward": float(r), "observation": _numbers(s), "has_frame": bool(demo.cameras)}
        for s, a, r in zip(state, action, reward, strict=True)
    ]


def _recorded_steps(folder: Path, number: int) -> list[dict[str, Any]]:
    rows = (row for row in episode_steps.read_steps(folder) if row["episode"] == number)
    return [
        {
            "action": _action(row["action"]),
            "reward": float(row["reward"]),
            "observation": _numbers(row.get("observation")),
            "has_frame": _picture(folder, number, t).is_file(),
        }
        for t, row in enumerate(islice(rows, MAX_REPLAY_STEPS))
    ]


def _picture(folder: Path, number: int, t: int) -> Path:
    return folder / episode_steps.FRAMES_DIR / str(number) / f"{t}.png"


def frame(meta: dict[str, Any], number: int, t: int) -> bytes:
    """A PNG of step ``t``: the picture kept with it, or what every camera saw, side by side."""
    from PIL import Image

    folder = Path(meta["path"])
    if meta["kind"] != demonstrations.KIND:
        file = _picture(folder, number, t).resolve()
        if not file.is_relative_to(folder.resolve()) or not file.is_file():
            raise DatasetError(f"Episode {number} has no picture of step {t}")
        return file.read_bytes()

    def seen() -> list[np.ndarray]:
        demo = demonstrations.read_meta(folder)
        entry = next((e for e in demo.episodes if e.episode == number), None)
        if entry is None or not 0 <= t < entry.length:
            raise DatasetError(f"The dataset has no step {t} of episode {number}")
        file = demonstrations.episode_file(folder, entry)
        return [read_rows(file, demonstrations.IMAGE_PREFIX + name, t, 1)[0] for name in demo.cameras]

    def draw() -> bytes:
        pictures = [Image.fromarray(picture) for picture in seen()]
        if not pictures:
            raise DatasetError(f"Episode {number} has no pictures")
        sheet = Image.new("RGB", (sum(p.width for p in pictures), max(p.height for p in pictures)))
        left = 0
        for picture in pictures:
            sheet.paste(picture, (left, 0))
            left += picture.width
        out = io.BytesIO()
        sheet.save(out, format="PNG")
        return out.getvalue()

    return _guard(draw)


def fingerprints(meta: dict[str, Any], numbers: list[int]) -> list[str]:
    """A hash of each episode's actions and observations, for finding episodes recorded twice."""
    folder = Path(meta["path"])
    if meta["kind"] == demonstrations.KIND:

        def of_arrays() -> list[str]:
            files = {e.episode: e for e in demonstrations.read_meta(folder).episodes}
            out = []
            for number in numbers:
                digest = hashlib.sha256()
                for name in ("state", "action"):
                    file = demonstrations.episode_file(folder, files[number])
                    digest.update(read_rows(file, name, 0, files[number].length).tobytes())
                out.append(digest.hexdigest())
            return out

        return _guard(of_arrays)

    def of_lines() -> list[str]:
        digests = {n: hashlib.sha256() for n in numbers}
        for row in episode_steps.read_steps(folder):
            if row["episode"] in digests:
                digests[row["episode"]].update(repr((row["observation"], row["action"])).encode())
        return [digests[n].hexdigest() for n in numbers]

    return _guard(of_lines)


# ---------------------------------------------------------------- keeping episodes


def save_as_dataset(
    folder: Path, name: str, project_id: str, execution_id: str | None, recorded_by: str
) -> dict[str, Any]:
    """Keep the episodes in ``folder`` as a dataset (the next version when the project has one of that name). Returns
    what the step's result says about it: {} without a name."""
    if not name.strip():
        return {}

    def copy(target: Path) -> Path:
        return Path(shutil.copytree(folder, target / folder.name))

    producer = {"execution_id": execution_id, "pipeline_name": recorded_by, "kind": "pipeline_run"}
    extra = {"produced_by": producer} if execution_id else None
    saved = default_dataset_store().create(name.strip(), project_id, copy, extra)
    return {"dataset_id": saved["id"], "dataset_name": saved["name"], "dataset_version": saved["version"]}
