"""Plugin API 2.0 kinds (D27 §5): a modality and a training program from a plugin."""

from __future__ import annotations

import sys
import textwrap
from collections.abc import Iterator
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest

from backend.core.engines.ml.modalities import MODALITIES
from backend.core.engines.ml.training.programs import PROGRAMS, ProgramParams, run_program
from backend.core.features.plugins.registry import PluginRegistry
from backend.core.pipeline.engine.stage_catalog import stage_catalog

POINTS = """
from backend.core.engines.ml.modalities import Modality
from backend.core.engines.ml.training.programs import ProgramSpec

MANIFEST = {"name": "points", "version": "1.0.0", "plugin_api": "2.0", "kinds": ["modality", "training_program"]}


def count_rows(params, hooks):
    return {"program": params.program, "rows": 3}


def register(context):
    context.register_modality(Modality("radar_sweep", "Radar sweeps"))
    context.register_training_program(
        ProgramSpec("point_counting", "Point counting", "Counts the points", f"{__name__}:count_rows", kind="runner")
    )
"""

CLASHING = """
from backend.core.engines.ml.modalities import Modality
from backend.core.engines.ml.training.programs import ProgramSpec

MANIFEST = {"name": "clashing", "version": "1.0.0", "plugin_api": "2.0", "kinds": ["modality", "training_program"]}


def register(context):
    context.register_modality(Modality("clash_points", "Clash points"))
    context.register_training_program(ProgramSpec("gan", "Another GAN", "", "x:y"))
"""

UNDECLARED = """
from backend.core.engines.ml.modalities import Modality

MANIFEST = {"name": "undeclared", "version": "1.0.0", "kinds": ["component"]}


def register(context):
    context.register_modality(Modality("sneaky", "Sneaky"))
"""


@pytest.fixture
def packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = tmp_path / "site"
    root.mkdir()
    monkeypatch.syspath_prepend(str(root))
    before = set(sys.modules)
    yield root
    for name in set(sys.modules) - before:
        sys.modules.pop(name, None)


def _registry(tmp_path: Path, root: Path, sources: dict[str, str]) -> PluginRegistry:
    points = []
    for module, source in sources.items():
        (root / f"{module}.py").write_text(textwrap.dedent(source), encoding="utf-8")
        points.append(EntryPoint(name=module, value=module, group="modelwright.plugins"))
    return PluginRegistry(tmp_path / "plugins", entry_point_source=lambda: points)


def _training_options(key: str) -> list[str]:
    training = next(s for s in stage_catalog() if s["id"] == "training")
    field = next(f for f in [*training["fields"], *training.get("advancedFields", [])] if f["key"] == key)
    return [o["value"] for o in field["options"]]


def test_a_plugin_adds_a_modality_and_a_program_that_runs_and_leaves_when_disabled(
    tmp_path: Path, packages: Path
) -> None:
    registry = _registry(tmp_path, packages, {"fake_points": POINTS})
    registry.startup()
    assert registry.get("points").status == "loaded"
    assert MODALITIES.get("radar_sweep").label == "Radar sweeps"
    assert "point_counting" in _training_options("graph_task")
    assert "radar_sweep" in _training_options("modality")
    result = run_program(ProgramParams(program="point_counting", dataset_path="x", output_dir=str(tmp_path)))
    assert result == {"program": "point_counting", "rows": 3}

    registry.update("points", False, None)
    assert "radar_sweep" not in MODALITIES and "point_counting" not in PROGRAMS
    assert "point_counting" not in _training_options("graph_task")


def test_a_plugin_cannot_replace_a_built_in_program_and_is_rolled_back(tmp_path: Path, packages: Path) -> None:
    registry = _registry(tmp_path, packages, {"fake_clashing": CLASHING})
    registry.startup()
    record = registry.get("clashing")
    assert record.status == "failed" and "already registered" in (record.error or "")
    assert "clash_points" not in MODALITIES  # what it added before the clash is undone
    assert PROGRAMS.get("gan").label != "Another GAN"


def test_a_kind_must_be_declared_in_the_manifest(tmp_path: Path, packages: Path) -> None:
    registry = _registry(tmp_path, packages, {"fake_undeclared": UNDECLARED})
    registry.startup()
    assert "does not declare the kind 'modality'" in (registry.get("undeclared").error or "")
    assert "sneaky" not in MODALITIES
