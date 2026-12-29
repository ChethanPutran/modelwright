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
from backend.core.features.plugins.registry import PluginRegistry, PluginStateError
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
    context.register_training_program(ProgramSpec("supervised", "Another one", "", "x:y"))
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


BASE = """
from backend.core.engines.ml.modalities import Modality

MANIFEST = {"name": "base", "version": "1.0.0", "kinds": ["modality"]}


def register(context):
    context.register_modality(Modality("base_data", "Base data"))
"""

# Named so that it is found before the plugin it needs.
ADDITION = """
from backend.core.engines.ml.modalities import MODALITIES, Modality

MANIFEST = {"name": "addition", "version": "1.0.0", "kinds": ["modality"], "requires": ["base"]}


def register(context):
    context.register_modality(Modality("more_data", "More " + MODALITIES.get("base_data").label))
"""


@pytest.fixture
def packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = tmp_path / "site"
    root.mkdir()
    monkeypatch.syspath_prepend(str(root))
    yield root
    for name in [m for m in sys.modules if m.startswith("fake_")]:  # only the plugins: platform modules stay loaded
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
    assert PROGRAMS.get("supervised").label != "Another one"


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


STAGE = """
from pathlib import Path

from pydantic import BaseModel, Field

from backend.core.pipeline.engine.plugin_stages import PluginStage, StageInput

MANIFEST = {"name": "line-tools", "version": "1.0.0", "plugin_api": "2.0", "kinds": ["stage"]}


class CountConfig(BaseModel):
    dataset_path: str = ""
    repeat: int = Field(2, ge=1, le=10)


def count(config, context):
    lines = Path(config.dataset_path).read_text().splitlines()
    context.hooks.report(50, f"{len(lines)} lines", {})
    out = context.output_dir / "counted.txt"
    out.write_text("\\n".join(lines * config.repeat))
    return {"artifacts": {"data": str(out)}, "summary": f"{len(lines) * config.repeat} lines"}


def register(context):
    context.register_stage(PluginStage(
        id="count_lines", name="Count lines", config=CountConfig, run=count,
        fields=[{"key": "repeat", "label": "Repeat", "type": "number", "default": 2, "min": 1, "max": 10}],
        inputs=[StageInput("dataset_path", "data")], produces=["data"],
    ))
"""

BAD_STAGE = """
from pydantic import BaseModel

from backend.core.pipeline.engine.plugin_stages import PluginStage

MANIFEST = {"name": "bad-stage", "version": "1.0.0", "plugin_api": "2.0", "kinds": ["stage"]}


class Empty(BaseModel):
    pass


def register(context):
    context.register_stage(PluginStage(id="training", name="Mine", config=Empty, run=None, fields=[]))
"""


def test_a_plugin_stage_is_listed_built_wired_and_run_like_a_built_in_one(tmp_path: Path, packages: Path) -> None:
    from types import SimpleNamespace

    from backend.common.job_models import PluginStageJob
    from backend.core.pipeline.engine.artifact_resolver import resolve_job_inputs
    from backend.core.pipeline.engine.rerun import stage_of
    from backend.core.pipeline.engine.stage_catalog import stage_palette

    registry = _registry(tmp_path, packages, {"fake_lines": STAGE})
    registry.startup()
    assert registry.get("line-tools").status == "loaded", registry.get("line-tools").error
    entry = next(s for s in stage_catalog() if s["id"] == "count_lines")
    assert entry["requires"] == ["data"] and entry["fields"][0]["key"] == "repeat"
    assert {"label": "Count lines", "stage": "count_lines", "icon": "plugins"} in stage_palette()[-1]["items"]

    source = settings_path("data", "lines.txt")
    source.write_text("one\ntwo\n")
    first = build_job("count_lines", {"repeat": 3})
    assert isinstance(first, PluginStageJob) and first.config.settings == {"dataset_path": "", "repeat": 3}
    upstream = SimpleNamespace(name="data", type="data_processing", metadata={"output": {"output_path": str(source)}})
    pipeline = SimpleNamespace(
        nodes={"up": upstream, "a": SimpleNamespace(name="a", type="plugin_stage", metadata={})},
        get_dependencies=lambda n: ["up"] if n == "a" else ["a"],
    )
    resolve_job_inputs(first, pipeline, "a")  # type: ignore[arg-type]
    assert first.config.settings["dataset_path"] == str(source)
    first.metadata["project_id"] = "default"
    result = asyncio.run(build_node_handlers()[JOB_TYPE_TO_NODE_TYPE["plugin_stage"]].execute(first))
    assert result["summary"] == "6 lines" and Path(result["data"]).read_text().count("\n") == 5
    assert result["produced"] == ["data"] and "artifacts" not in result  # "artifacts" is the store's (uploads)

    # A second step of it reads the first one's output through the resolver.
    pipeline.nodes["a"].metadata["output"] = result
    pipeline.nodes["b"] = SimpleNamespace(name="b", type="plugin_stage", metadata={})
    second = build_job("count_lines", {})
    resolve_job_inputs(second, pipeline, "b")  # type: ignore[arg-type]
    assert second.config.settings["dataset_path"] == result["data"]

    # With an object store the upload hook records its copies under "artifacts"; the wiring still finds the output.
    from backend.core.platform.storage.step_artifacts import upload_outputs

    class Store:
        def put(self, local: Path, prefix: str) -> str:
            return f"s3://bucket/{prefix}"

    uploaded = upload_outputs(first, result, Store())  # type: ignore[arg-type]
    assert uploaded == {"data": f"s3://bucket/runs/adhoc/{first.job_id}/data"}
    result["artifacts"] = uploaded
    third = build_job("count_lines", {})
    resolve_job_inputs(third, pipeline, "b")  # type: ignore[arg-type]
    assert third.config.settings["dataset_path"] == result["data"]
    assert stage_of("plugin_stage", first.config.model_dump()) == "count_lines"

    with pytest.raises(ValueError, match="repeat"):
        build_job("count_lines", {"repeat": 99})
    registry.update("line-tools", False, None)
    assert build_job("count_lines", {}) is None
    assert all(s["id"] != "count_lines" for s in stage_catalog())


def test_a_plugin_stage_cannot_take_a_built_in_id(tmp_path: Path, packages: Path) -> None:
    registry = _registry(tmp_path, packages, {"fake_bad_stage": BAD_STAGE})
    registry.startup()
    assert "pipeline stage 'training' is built in" in (registry.get("bad-stage").error or "")


ENVIRONMENT = """
from backend.core.engines.ml.environments import ActionSpace, EnvironmentSpec

MANIFEST = {"name": "corridors", "version": "1.0.0", "plugin_api": "2.0", "kinds": ["environment"]}


class Corridor:
    # Walk right to the end of a corridor of ``length`` cells: -0.1 a step, +1 at the end.

    def __init__(self, length):
        self.length, self.position = length, 0

    def reset(self, seed=None):
        self.position = 0
        return [self.position], {}

    def step(self, action):
        self.position = max(0, self.position + (1 if action == 1 else -1))
        done = self.position == self.length
        return [self.position], (1.0 if done else -0.1), done, False, {}


def register(context):
    from pydantic import BaseModel

    class Options(BaseModel):
        length: int = 3

    context.register_environment(EnvironmentSpec(
        "corridor", "Corridor", (1,), ActionSpace("discrete", 2), lambda o: Corridor(o.length), options_model=Options,
    ))
"""


def test_a_plugin_environment_is_listed_made_with_options_and_rolled_out(tmp_path: Path, packages: Path) -> None:
    from backend.core.engines.ml.environments import ENVIRONMENTS, environment_options, make_environment, rollout

    registry = _registry(tmp_path, packages, {"fake_corridors": ENVIRONMENT})
    registry.startup()
    assert registry.get("corridors").status == "loaded", registry.get("corridors").error
    assert {"value": "corridor", "label": "Corridor", "disabled": False} in environment_options()
    episode = rollout(make_environment("corridor", {"length": 4}), lambda observation: 1, max_steps=10)
    assert episode.steps == 4 and episode.finished and round(episode.total_reward, 2) == 0.7
    wandering = rollout(make_environment("corridor"), lambda observation: 0, max_steps=5)
    assert wandering.steps == 5 and not wandering.finished
    with pytest.raises(ValueError, match="length"):
        make_environment("corridor", {"length": "far"})
    registry.update("corridors", False, None)
    assert "corridor" not in ENVIRONMENTS


BACKENDS = """
from backend.core.platform.backends import ExecutionBackend, StorageBackend

MANIFEST = {
    "name": "far-away", "version": "1.0.0", "plugin_api": "2.0", "kinds": ["execution_backend", "storage_backend"],
}


class Vault:
    def __init__(self, bucket):
        self.bucket = bucket


class Courier:
    async def start(self):
        pass

    async def stop(self):
        pass

    async def dispatch(self, node_type, job):
        return {"ran": node_type}


def register(context):
    context.register_execution_backend(ExecutionBackend("courier", "Courier", "Steps go by courier.", Courier))
    context.register_storage_backend(StorageBackend("vault", "Vault", lambda settings: Vault(settings.S3_BUCKET)))
"""


def test_plugin_backends_are_chosen_by_the_settings_and_listed(
    tmp_path: Path, packages: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.pipeline.compute.service import backends
    from backend.core.platform import backends as backend_module
    from backend.core.platform.config import settings
    from backend.core.platform.settings_catalog import settings_catalog
    from backend.core.platform.storage.artifact_store import (
        ArtifactStoreError,
        get_artifact_store,
        reset_artifact_store,
    )

    monkeypatch.setattr(backend_module, "load_plugins", lambda: None)  # the test's registry is the only one
    registry = _registry(tmp_path, packages, {"fake_far": BACKENDS})
    registry.startup()
    assert registry.get("far-away").status == "loaded", registry.get("far-away").error
    choices = {
        f.key: [o.value for o in f.options or []]
        for section in settings_catalog()
        for group in section.groups
        for f in group.fields
        if f.key in ("ORCHESTRATION_BACKEND", "ARTIFACT_STORE")
    }
    assert "courier" in choices["ORCHESTRATION_BACKEND"] and "vault" in choices["ARTIFACT_STORE"]
    assert {"id": "courier", "state": "available"}.items() <= next(
        b for b in backends() if b["id"] == "courier"
    ).items()
    dispatcher = backend_module.execution_backend("courier").make()
    assert asyncio.run(dispatcher.dispatch("model_training", None)) == {"ran": "model_training"}

    monkeypatch.setattr(settings, "ARTIFACT_STORE", "vault")
    reset_artifact_store()
    try:
        assert get_artifact_store().bucket == settings.S3_BUCKET
        registry.update("far-away", False, None)
        reset_artifact_store()
        with pytest.raises(ArtifactStoreError, match="no enabled plugin adds it"):
            get_artifact_store()
    finally:
        reset_artifact_store()
    with pytest.raises(backend_module.UnknownBackendError, match="ORCHESTRATION_BACKEND='courier'"):
        backend_module.execution_backend("courier")


def test_a_plugin_backend_cannot_take_a_built_in_id(tmp_path: Path, packages: Path) -> None:
    source = BACKENDS.replace('ExecutionBackend("courier"', 'ExecutionBackend("local"')
    registry = _registry(tmp_path, packages, {"fake_far_ray": source})
    registry.startup()
    assert "execution backend 'local' is already registered" in (registry.get("far-away").error or "")


HUB_AND_METRIC = """
from backend.core.engines.ml.evaluation.metrics import Metric
from backend.core.features.data_sources.connectors import DatasetHub

MANIFEST = {"name": "shelf", "version": "1.0.0", "plugin_api": "2.0", "kinds": ["connector", "metric"]}


class Shelf:
    def __init__(self, credentials):
        self.credentials = credentials

    def check_ref(self, ref):
        return ref

    def search(self, q, limit):
        return [{"ref": "shelf/" + q, "credentials": self.credentials}][:limit]

    def details(self, ref):
        return {"ref": ref}

    def fetch(self, ref, dest, scratch, check):
        return {}


def wrong_share(outputs, targets):
    return float((outputs.argmax(dim=1) != targets).float().mean())


def broken(outputs, targets):
    raise RuntimeError("no")


def register(context):
    context.register_connector(DatasetHub("shelf", "The shelf", "Sh", "#123456", Shelf, needs_secret=True))
    context.register_metric(Metric("wrong_share", "Wrong share", ("classification",), wrong_share, False))
    context.register_metric(Metric("broken", "Broken", ("classification",), broken))
"""


def test_a_plugin_hub_is_listed_and_searched_through_its_connector(tmp_path: Path, packages: Path) -> None:
    from backend.core.features.data_sources import connectors, providers

    registry = _registry(tmp_path, packages, {"fake_shelf": HUB_AND_METRIC})
    registry.startup()
    assert registry.get("shelf").status == "loaded", registry.get("shelf").error
    listed = next(p for p in providers.providers() if p["id"] == "shelf")
    assert listed["kind"] == "hub" and listed["needs_secret"] and listed["result_types"] == ["datasets"]
    assert providers.hub("shelf")["name"] == "The shelf" and providers.has_connector("shelf")
    connector = connectors.make_connector("shelf", "me:key")
    assert connector.search("birds", 5) == [{"ref": "shelf/birds", "credentials": "me:key"}]
    registry.update("shelf", False, None)
    assert all(p["id"] != "shelf" for p in providers.providers()) and not providers.has_connector("shelf")


def test_plugin_metrics_are_labelled_ranked_and_computed_for_their_task(tmp_path: Path, packages: Path) -> None:
    import torch

    from backend.core.engines.ml.evaluation import metrics

    registry = _registry(tmp_path, packages, {"fake_shelf_metrics": HUB_AND_METRIC})
    registry.startup()
    assert metrics.METRIC_LABELS["wrong_share"] == "Wrong share" and "wrong_share" not in metrics.HIGHER_IS_BETTER
    outputs, targets = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0], [2.0, 0.0]]), torch.tensor([0, 1, 1, 1])
    assert metrics.plugin_metrics("classification", outputs, targets) == {"wrong_share": 0.5}  # broken is left out
    assert metrics.plugin_metrics("regression", outputs, targets) == {}
    registry.update("shelf", False, None)
    assert (
        "wrong_share" not in metrics.METRIC_LABELS and metrics.plugin_metrics("classification", outputs, targets) == {}
    )


def test_a_plugin_metric_cannot_take_a_built_in_id(tmp_path: Path, packages: Path) -> None:
    registry = _registry(
        tmp_path, packages, {"fake_shelf_acc": HUB_AND_METRIC.replace('Metric("wrong_share"', 'Metric("accuracy"')}
    )
    registry.startup()
    assert "metric 'accuracy': metric 'accuracy' is already registered" in (registry.get("shelf").error or "")


VIEW_STAGE = """
from pydantic import BaseModel

from backend.core.pipeline.engine.plugin_stages import PluginStage

MANIFEST = {"name": "painter", "version": "1.0.0", "plugin_api": "2.0", "kinds": ["stage"]}


class Settings(BaseModel):
    escape: bool = False


def run(config, context):
    (context.output_dir / "canvas.png").write_bytes(b"png")
    shown = "../../canvas.png" if config.escape else "canvas.png"
    views = [{"viewer": "image_grid", "title": "Canvas", "files": [shown]}]
    return {"artifacts": {"report": str(context.output_dir)}, "views": views}


def register(context):
    fields = [{"key": "escape", "label": "Escape", "type": "boolean", "default": False}]
    context.register_stage(PluginStage(id="paint", name="Paint", config=Settings, run=run, fields=fields))
"""


def test_a_plugin_stage_returns_views_the_core_checks(tmp_path: Path, packages: Path) -> None:
    registry = _registry(tmp_path, packages, {"fake_painter": VIEW_STAGE})
    registry.startup()
    assert registry.get("painter").status == "loaded", registry.get("painter").error
    handler = build_node_handlers()[JOB_TYPE_TO_NODE_TYPE["plugin_stage"]]
    job = build_job("paint", {})
    job.metadata["project_id"] = "default"
    result = asyncio.run(handler.execute(job))
    assert result["views"] == [{"viewer": "image_grid", "title": "Canvas", "files": ["canvas.png"], "captions": None}]
    escaping = build_job("paint", {"escape": True})
    escaping.metadata["project_id"] = "default"
    with pytest.raises(Exception, match=r"views that cannot be shown: .*outside the step's output folder"):
        asyncio.run(handler.execute(escaping))
    registry.update("painter", False, None)


def test_a_plugin_loads_after_the_one_it_requires_which_then_cannot_be_disabled(tmp_path: Path, packages: Path) -> None:
    registry = _registry(tmp_path, packages, {"fake_addition": ADDITION, "fake_base": BASE})
    registry.startup()
    assert [r.status for r, _ in registry.records()] == ["loaded", "loaded"]
    assert MODALITIES.get("more_data").label == "More Base data"
    with pytest.raises(PluginStateError, match="addition cannot run without base; disable addition first"):
        registry.update("base", False, None)
    registry.update("addition", False, None)
    registry.update("base", False, None)
    with pytest.raises(PluginStateError, match="addition needs base; install or enable that first"):
        registry.update("addition", True, None)
    assert "base_data" not in MODALITIES and "more_data" not in MODALITIES


def test_a_plugin_waits_for_the_one_it_requires(tmp_path: Path, packages: Path) -> None:
    alone = _registry(tmp_path, packages, {"fake_addition": ADDITION})
    alone.startup()
    record = alone.get("addition")
    assert record.status == "failed" and record.error == "It needs base: install or enable that first."

    both = _registry(tmp_path, packages, {"fake_addition": ADDITION, "fake_base": BASE})
    state = tmp_path / "plugins" / "state.json"
    entries = json.loads(state.read_text())
    entries["base"] = {**entries["addition"], "enabled": False}
    state.write_text(json.dumps(entries))
    both.startup()
    assert both.get("addition").status == "failed"
    both.update("base", True, None)
    assert both.get("addition").status == "loaded" and both.get("addition").error is None
    both.update("addition", False, None)
    both.update("base", False, None)


def test_plugins_that_require_each_other_fail_without_a_loop(tmp_path: Path, packages: Path) -> None:
    circle = BASE.replace('"kinds": ["modality"]', '"kinds": ["modality"], "requires": ["addition"]')
    registry = _registry(tmp_path, packages, {"fake_addition": ADDITION, "fake_base": circle})
    registry.startup()
    assert {r.status for r, _ in registry.records()} == {"failed"}
    assert "base_data" not in MODALITIES
