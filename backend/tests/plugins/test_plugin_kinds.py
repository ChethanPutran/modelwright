"""Plugin API 2.0 kinds (D27 §5): a modality, a training program, an optimization method and an evaluator from a
plugin."""

from __future__ import annotations

import asyncio
import json
import sys
import textwrap
from collections.abc import Iterator
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest

from backend.core.engines.ml.evaluation.evaluators import EVALUATORS
from backend.core.engines.ml.modalities import MODALITIES
from backend.core.engines.ml.optimization.methods import OPTIMIZATIONS
from backend.core.engines.ml.runtime.made_by import mark_made_by_plugin
from backend.core.engines.ml.training.programs import PROGRAMS, ProgramParams, run_program
from backend.core.features.plugins.registry import PluginRegistry
from backend.core.pipeline.engine.handlers.registry import JOB_TYPE_TO_NODE_TYPE, build_node_handlers
from backend.core.pipeline.engine.job_builder import build_job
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


SCORER = """
import json
from pathlib import Path

from backend.core.engines.ml.evaluation.evaluators import Evaluator
from backend.core.engines.ml.optimization.methods import OptimizationMethod
from backend.core.engines.ml.runtime.made_by import made_by_plugin

MANIFEST = {"name": "scorer", "version": "1.0.0", "plugin_api": "2.0", "kinds": ["optimization", "evaluator"]}


def shrink(model_path, output_dir, sparsity, dataset_path, report):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "weights.txt").write_text("small")
    report(50, "halving")
    metrics = {"size_before_mb": 2.0, "size_after_mb": 1.0, "speedup": 1.5, "compression_ratio": 2.0}
    return {"model_path": str(output_dir), "metrics": metrics}


def score(model_path, dataset_path, report, may_read):
    rows = len(Path(dataset_path).read_text().splitlines())
    return {"metrics": {"episodes": rows, "mean_return": 7.5}, "summary": f"mean return 7.5 over {rows} episodes"}


def register(context):
    context.register_optimization(OptimizationMethod("halving", "Halving", shrink))
    context.register_evaluator(Evaluator("returns", "Returns", lambda path: made_by_plugin(path) == "scorer", score))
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


def _run(stage: str, settings: dict[str, object]) -> dict[str, object]:
    job = build_job(stage, settings)
    assert job is not None
    job.metadata["project_id"] = "default"
    return asyncio.run(build_node_handlers()[JOB_TYPE_TO_NODE_TYPE[stage]].execute(job))


def test_a_plugin_adds_an_optimization_and_an_evaluator_the_steps_run(tmp_path: Path, packages: Path) -> None:
    registry = _registry(tmp_path, packages, {"fake_scorer": SCORER})
    registry.startup()
    assert registry.get("scorer").status == "loaded"
    optimization = next(s for s in stage_catalog() if s["id"] == "optimization")
    kinds = next(f for f in optimization["fields"] if f["key"] == "optimization_type")["options"]
    assert {"value": "halving", "label": "Halving"}.items() <= next(o for o in kinds if o["value"] == "halving").items()

    model = settings_path("models", "policy")
    model.mkdir(parents=True)
    (model / "config.json").write_text(json.dumps({"made": "by a plugin"}))
    mark_made_by_plugin(model, "scorer")
    episodes = settings_path("data", "episodes.txt")
    episodes.write_text("a\nb\nc\n")

    optimized = _run("optimization", {"input_model_path": str(model), "optimization_type": "halving"})
    assert optimized["optimization_type"] == "halving" and optimized["metrics"]["speedup"] == 1.5
    assert (Path(str(optimized["model_path"])) / "weights.txt").read_text() == "small"

    evaluated = _run("evaluation", {"model_path": str(model), "dataset_path": str(episodes)})
    assert evaluated["metrics"] == {"episodes": 3, "mean_return": 7.5}
    assert evaluated["summary"] == "mean return 7.5 over 3 episodes"
    assert evaluated["evaluator"] == "returns"

    registry.update("scorer", False, None)
    assert "halving" not in OPTIMIZATIONS and "returns" not in EVALUATORS
    with pytest.raises(ValueError, match="made by the plugin 'scorer'"):
        _run("evaluation", {"model_path": str(model), "dataset_path": str(episodes)})


def settings_path(*parts: str) -> Path:
    from backend.core.platform.config import settings

    path = Path(settings.RUNTIME_PATH, "plugin-kinds-test", *parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


CONTENT = """
from dataclasses import replace

from backend.core.engines.model_studio.templates import get_template
from backend.core.features.samples import guided
from backend.core.features.samples.library import SAMPLES
from backend.core.pipeline.engine.templates import TEMPLATES

MANIFEST = {"name": "starter-pack", "version": "1.0.0", "plugin_api": "2.0", "kinds": ["content"]}

BASE = next(s for s in SAMPLES if s.graph_template)
PIPELINE = next(t for t in TEMPLATES if t.id == BASE.pipeline_template_id).model_copy(
    update={"id": "pack_pipeline", "name": "Pack pipeline"}
)
GRAPH = {**get_template(BASE.graph_template), "id": "pack_graph", "name": "Pack graph"}
SAMPLE = replace(BASE, id="pack_sample", title="Pack sample", pipeline_template_id="pack_pipeline", graph_template="pack_graph")
GUIDE = replace(guided.GUIDE, sample=replace(guided.GUIDE.sample, id="pack_guide"))


def register(context):
    context.register_content(pipeline_templates=[PIPELINE], graph_templates=[GRAPH], samples=[SAMPLE], guides=[GUIDE])
"""

CONTENT_CLASH = """
from dataclasses import replace

from backend.core.features.samples.library import SAMPLES

MANIFEST = {"name": "clash-pack", "version": "1.0.0", "plugin_api": "2.0", "kinds": ["content"]}


def register(context):
    context.register_content(samples=[replace(SAMPLES[0], pipeline_template_id="nowhere")])
"""


def test_a_plugin_adds_templates_samples_and_a_guided_project_and_takes_them_away(
    tmp_path: Path, packages: Path
) -> None:
    from backend.core.engines.model_studio import templates as graph_templates
    from backend.core.features.samples import guided_projects, sample_projects
    from backend.core.pipeline.engine import templates as pipeline_templates

    registry = _registry(tmp_path, packages, {"fake_pack": CONTENT})
    registry.startup()
    assert registry.get("starter-pack").status == "loaded", registry.get("starter-pack").error
    assert "pack_pipeline" in {t.id for t in pipeline_templates.gallery().templates}
    assert "pack_graph" in {t.id for t in graph_templates.listed()}
    assert next(s for s in sample_projects() if s["id"] == "pack_sample")["available"] is True
    assert "pack_guide" in {g["id"] for g in guided_projects()}

    registry.update("starter-pack", False, None)
    assert "pack_pipeline" not in {t.id for t in pipeline_templates.gallery().templates}
    assert "pack_graph" not in {t.id for t in graph_templates.listed()}
    assert "pack_sample" not in {s["id"] for s in sample_projects()}
    assert "pack_guide" not in {g["id"] for g in guided_projects()}


def test_plugin_content_must_not_clash_or_name_missing_templates(tmp_path: Path, packages: Path) -> None:
    from backend.core.features.samples.library import SAMPLES

    before = list(SAMPLES)
    registry = _registry(tmp_path, packages, {"fake_clash_pack": CONTENT_CLASH})
    registry.startup()
    error = registry.get("clash-pack").error or ""
    assert "is already registered" in error and "no pipeline template 'nowhere'" in error
    assert before == SAMPLES
