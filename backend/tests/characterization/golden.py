"""Records of what a run produced, kept in ``golden/`` and compared with later runs.

Numbers are compared with a tolerance (processors differ in the last digits of a sum). Timings and temporary paths are
left out. ``MW_RECORD_GOLDEN=1`` writes the records instead of comparing: only for a deliberate change of behaviour,
never to make a moved trainer pass.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from safetensors.torch import load_file, save_file

from backend.core.engines.ml.runtime.hooks import RunHooks

GOLDEN = Path(__file__).parent / "golden"
RECORD = os.environ.get("MW_RECORD_GOLDEN") == "1"
TOLERANCE = {"rel": 2e-4, "abs": 2e-4}
VOLATILE = {
    "seconds",
    "train_seconds",
    "train_runtime",
    "train_samples_per_second",
    "train_steps_per_second",
    "eval_runtime",
    "eval_samples_per_second",
    "eval_steps_per_second",
    "total_flos",
}


def clean(value: Any, root: Path) -> Any:
    """``value`` as JSON would hold it, without timings and with the run's folder written as ``<tmp>``."""
    if isinstance(value, Mapping):
        return {str(k): clean(v, root) for k, v in value.items() if k not in VOLATILE}
    if isinstance(value, (list, tuple)):
        return [clean(v, root) for v in value]
    if isinstance(value, (str, Path)):
        text = str(value).replace(str(root.resolve()), "<tmp>").replace(str(root), "<tmp>")
        # pytest numbers its folders by what ran before: the number is not part of what the trainer did.
        return re.sub(r"(<tmp>/[A-Za-z_]+?)\d+(?=/|$)", r"\1", text)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def files(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def _compare(expected: Any, actual: Any, where: str) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{where}: {actual!r} is not a mapping"
        assert sorted(actual) == sorted(expected), f"{where}: keys differ"
        for key, value in expected.items():
            _compare(value, actual[key], f"{where}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), f"{where}: {actual!r} != {expected!r}"
        for i, value in enumerate(expected):
            _compare(value, actual[i], f"{where}[{i}]")
    elif isinstance(expected, float) and not isinstance(actual, bool) and isinstance(actual, (int, float)):
        assert actual == pytest.approx(expected, **TOLERANCE), where
    else:
        assert actual == expected and type(actual) is type(expected), f"{where}: {actual!r} != {expected!r}"


def check(name: str, record: Any, root: Path) -> None:
    """Compare ``record`` with ``golden/<name>.json``; ``root`` is the folder the run's paths are written under."""
    path = GOLDEN / f"{name}.json"
    actual = json.loads(json.dumps(clean(record, root)))
    if RECORD:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(actual, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    assert path.is_file(), f"No record {path.name}"
    _compare(json.loads(path.read_text(encoding="utf-8")), actual, name)


def check_weights(name: str, weights: Mapping[str, Any]) -> None:
    """Compare a model's weights with ``golden/<name>.safetensors``."""
    path = GOLDEN / f"{name}.safetensors"
    actual = {k: v.detach().cpu().contiguous().clone() for k, v in weights.items()}
    if RECORD:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(actual, str(path))
    expected = load_file(str(path))
    assert sorted(actual) == sorted(expected), f"{name}: weight names differ"
    for key, value in expected.items():
        assert actual[key].shape == value.shape and actual[key].dtype == value.dtype, f"{name}: {key}"
        gap = float((actual[key].double() - value.double()).abs().max()) if value.numel() else 0.0
        assert gap <= 5e-4, f"{name}: {key} differs by {gap}"


def old_checkpoint(name: str, written: Path, into: Path, leave_out: tuple[str, ...] = ()) -> Path:
    """A copy, in ``into``, of the checkpoint the code of the record wrote (kept in ``golden/<name>/``): the file
    ``written``, or the folder without the files matching ``leave_out``."""
    kept = GOLDEN / name
    if RECORD:
        shutil.rmtree(kept, ignore_errors=True)
        if written.is_dir():
            shutil.copytree(written, kept, ignore=shutil.ignore_patterns(*leave_out))
        else:
            kept.mkdir(parents=True)
            shutil.copy(written, kept / written.name)
    shutil.copytree(kept, into)
    return into


class Recorder:
    """Run hooks that keep every reported metric, and stop the run once a report matches ``stop_when``."""

    def __init__(self, stop_when: Callable[[dict[str, Any]], bool] | None = None) -> None:
        self.metrics: list[dict[str, Any]] = []
        self.checkpoints = 0
        self._stop_when = stop_when
        self._stop = False
        self.hooks = RunHooks(report=self._report, control=self._control, checkpoint_saved=self._saved)

    def _report(self, progress: float | None, message: str, metrics: dict[str, Any]) -> None:
        if metrics:
            self.metrics.append(dict(metrics))
        if self._stop_when is not None and self._stop_when(metrics):
            self._stop = True

    def _control(self) -> str | None:
        return "stopped" if self._stop else None

    def _saved(self) -> None:
        self.checkpoints += 1
