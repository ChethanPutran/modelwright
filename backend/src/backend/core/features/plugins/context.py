"""What a plugin's ``register(context)`` may do: add Model Studio components, cloud deployment targets, data-pipeline
frameworks and steps, processing engines of the Preprocessing and Featurize stages, data-generation verifiers, and
(plugin API 2.0, D27 §5) modalities, training programs, optimization methods, evaluators, content, pipeline
stages, environments, execution and storage backends, dataset hubs and metrics.

Every registration is recorded with its undo, so disabling a plugin, or a ``register`` that fails halfway, leaves the
platform exactly as it was.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from backend.core.engines.data_collection.sources import SourceScraper, register_scraper
from backend.core.engines.data_generation.kinds import GeneratorKind, register_kind
from backend.core.engines.data_generation.verifiers import Verifier, register_verifier
from backend.core.engines.ml.backends import BACKENDS, Backend
from backend.core.engines.ml.components import COMPONENTS as PIPELINE_COMPONENTS
from backend.core.engines.ml.components import ComponentSpec
from backend.core.engines.ml.environments import ENVIRONMENTS, EnvironmentSpec
from backend.core.engines.ml.evaluation.benchmarks import BENCHMARKS, Benchmark
from backend.core.engines.ml.evaluation.evaluators import EVALUATORS, Evaluator
from backend.core.engines.ml.evaluation.judges import JUDGES, JudgeSpec
from backend.core.engines.ml.evaluation.metrics import Metric, add_metric
from backend.core.engines.ml.modalities import MODALITIES, Modality
from backend.core.engines.ml.modalities.text.adapters import STRATEGIES, Strategy
from backend.core.engines.ml.optimization.methods import OPTIMIZATIONS, OptimizationMethod
from backend.core.engines.ml.processing_engines import ProcessingEngine, register_engine
from backend.core.engines.ml.registry import Registry
from backend.core.engines.ml.runtime.values import Batcher
from backend.core.engines.ml.runtime.values import register_kind as register_value_kind
from backend.core.engines.ml.runtime.values import unregister_kind as unregister_value_kind
from backend.core.engines.ml.serving.cloud.base import CloudTarget
from backend.core.engines.ml.serving.cloud.registry import register_target
from backend.core.engines.ml.serving.runtimes import ServingRuntime, register_runtime
from backend.core.engines.ml.training.finetuning_methods import METHODS, FinetuningMethod
from backend.core.engines.ml.training.programs import PROGRAMS, ProgramSpec
from backend.core.engines.model_studio.components import CATEGORIES, COMPONENTS, Component, register
from backend.core.features.data_pipelines.frameworks import DataFramework, register_framework
from backend.core.features.data_pipelines.steps import StepDef, register_step
from backend.core.features.data_sources.connectors import DatasetHub
from backend.core.features.data_sources.providers import add_hub
from backend.core.pipeline.compute.agent.launchers import Launcher, register_launcher
from backend.core.pipeline.compute.cloud.base import CloudComputeTarget
from backend.core.pipeline.compute.cloud.registry import register_provider
from backend.core.pipeline.compute.environments import EnvironmentRule, register_rule
from backend.core.platform.backends import (
    BUILT_IN_EXECUTION,
    BUILT_IN_STORAGE,
    EXECUTION_BACKENDS,
    STORAGE_BACKENDS,
    ExecutionBackend,
    StorageBackend,
)
from backend.core.platform.features import Feature, add_feature
from backend.core.platform.first_party import is_installed, provider
from backend.core.platform.trackers import Tracker, add_tracker

if TYPE_CHECKING:
    from backend.core.features.samples.catalog import Guide, Sample
    from backend.core.pipeline.engine.plugin_stages import PluginStage
    from backend.core.pipeline.engine.template_defs import TemplateDef

def _value_type(name: str, batcher: Batcher) -> Callable[[], None]:
    register_value_kind(name, batcher)
    return lambda: unregister_value_kind(name)


COMPONENT_PREFIX = "plugin."
NAME_FIELDS = ("label", "title", "name", "id")


class PluginError(RuntimeError):
    """A plugin broke a rule of the plugin API (wrong kind, name clash, bad id)."""


def _name_of(entry: object) -> str:
    """What people call an entry: its label, title or name, else its id."""
    values = entry if isinstance(entry, Mapping) else {k: getattr(entry, k, None) for k in NAME_FIELDS}
    return next((v for v in map(values.get, NAME_FIELDS) if isinstance(v, str) and v), "?")


class PluginContext:
    """Passed to a plugin's ``register``; collects what it registered so it can be removed again."""

    def __init__(self, plugin_id: str, kinds: Iterable[str]) -> None:
        self.plugin_id = plugin_id
        self._kinds = frozenset(kinds)
        self._undo: list[Callable[[], None]] = []
        self.added: dict[str, list[str]] = {}  # the names of what it registered, by kind; content by what it is

    def register_components(self, components: list[Component], categories: list[dict[str, str]] | None = None) -> None:
        """Add component pack components (kind ``component``). Ids must start with ``plugin.`` and be unused; a
        component's own helper classes go in ``Component.helper_sources``. A component that moved here from the core
        keeps its id: the plugin's ``provides`` in ``first_party`` names it (D27 §7)."""
        self._require_kind("component")
        refs = [c.ref for c in components]
        for component in components:
            source = provider("component", component.id)
            moved = source is not None and is_installed(source, {self.plugin_id})
            if not component.id.startswith(COMPONENT_PREFIX) and not moved:
                raise PluginError(f"component id {component.id!r} must start with {COMPONENT_PREFIX!r}")
        clashes = [ref for ref in refs if ref in COMPONENTS]
        if clashes or len(set(refs)) != len(refs):
            raise PluginError(f"component(s) already registered: {', '.join(clashes) or 'duplicate ids in the list'}")
        added_categories = [c for c in categories or [] if c not in CATEGORIES]
        register(components, categories or [])

        def undo() -> None:
            for ref in refs:
                COMPONENTS.pop(ref, None)
            used = {c.category for c in COMPONENTS.values()}
            for category in added_categories:
                if category["id"] not in used and category in CATEGORIES:
                    CATEGORIES.remove(category)

        self._undo.append(undo)
        self._note("component", *components)

    def register_cloud_target(self, target: type[CloudTarget]) -> None:
        """Add a managed-cloud deployment target (kind ``deployment_target``)."""
        self._require_kind("deployment_target")
        self._add_undo(lambda: register_target(target), f"deployment target {target.id!r}")
        self._note("deployment_target", target)

    def register_compute_provider(self, target: type[CloudComputeTarget]) -> None:
        """Add a provider of GPU machines (kind ``compute_provider``): the Compute screen lists it with its fields, and
        creates and deletes machines through it."""
        self._require_kind("compute_provider")
        self._add_undo(lambda: register_provider(target), f"compute provider {target.id!r}")
        self._note("compute_provider", target)

    def register_compute_runtime(self, launcher: type[Launcher]) -> None:
        """Add a runtime a node can run its workers in (kind ``compute_runtime``). Its id must be a ``Runtime``; the node's
        agent uses it, so the plugin is needed on that machine too."""
        self._require_kind("compute_runtime")
        self._add_undo(lambda: register_launcher(launcher), f"compute runtime {launcher.id!r}")
        self._note("compute_runtime", launcher)

    def register_data_framework(self, framework: DataFramework) -> None:
        """Add a framework the data-pipeline table steps can run on (kind ``data_framework``)."""
        self._require_kind("data_framework")
        try:
            self._undo.append(register_framework(framework))
        except ValueError as exc:
            raise PluginError(str(exc)) from exc
        self._note("data_framework", framework)

    def register_data_step(self, step: StepDef) -> None:
        """Add a data-pipeline step (kind ``data_step``): it shows in the step palette and runs like a built-in step."""
        self._require_kind("data_step")
        try:
            self._undo.append(register_step(step))
        except ValueError as exc:
            raise PluginError(str(exc)) from exc
        self._note("data_step", step)

    def register_processing_engine(self, engine: ProcessingEngine) -> None:
        """Add an engine of the Preprocessing and Featurize stages (kind ``processing_engine``); with an
        ``environment``, the steps that choose it run on compute units of that environment."""
        self._require_kind("processing_engine")
        try:
            self._undo.append(register_engine(engine))
        except ValueError as exc:
            raise PluginError(str(exc)) from exc
        self._note("processing_engine", engine)
        if engine.environment:
            stages = (["preprocessing"] if engine.preprocess_text else []) + (["featurize"] if engine.featurize else [])
            for stage in stages:
                self._undo.append(register_rule(EnvironmentRule(stage, "engine", engine.id, engine.environment)))

    def register_scraper(self, scraper: type[SourceScraper]) -> None:
        """Add a source of the Data collection step (kind ``scraper``): the form lists it, and it runs beside the others
        with the shared limits, pause and stop. It fetches through ``self.http``, the polite client."""
        self._require_kind("scraper")
        self._add_undo(lambda: register_scraper(scraper), f"scraper {scraper.id!r}")
        self._note("scraper", scraper)

    def register_generator(self, kind: GeneratorKind) -> None:
        """Add a kind of data generator (kind ``generator``): the Generators screen lists it with a form made from its
        settings, and previews, runs and the Generator step of data pipelines call its ``generate``."""
        self._require_kind("generator")
        self._add_undo(lambda: register_kind(kind), f"generator kind {kind.id!r}")
        self._note("generator", kind)

    def register_data_verifier(self, verifier: Verifier) -> None:
        """Add a check over generated records (kind ``data_verifier``): generators of its modalities can add it to
        their verifier chain."""
        self._require_kind("data_verifier")
        try:
            self._undo.append(register_verifier(verifier))
        except ValueError as exc:
            raise PluginError(str(exc)) from exc
        self._note("data_verifier", verifier)

    def register_modality(self, modality: Modality) -> None:
        """Add a data type (kind ``modality``): the training, featurize and optimization stages list it, and its hooks
        (readers, featurizer, model loader) run like a built-in modality's."""
        self._require_kind("modality")
        self._add(MODALITIES, modality.name, modality)
        self._note("modality", modality)

    def register_pipeline_component(self, spec: ComponentSpec) -> None:
        """Add a component a training run is assembled from (kind ``pipeline_component``, D29 §5): a source, a
        preprocessing, a model, a loss or a metric; the training step lists it under Custom components."""
        self._require_kind("pipeline_component")
        self._add(PIPELINE_COMPONENTS, spec.name, spec)
        self._note("pipeline_component", spec)

    def register_value_type(self, name: str, batcher: Batcher) -> None:
        """Add a kind of value components exchange (kind ``pipeline_component``): ``batcher`` joins several."""
        self._require_kind("pipeline_component")
        self._add_undo(lambda: _value_type(name, batcher), f"value type {name!r}")

    def register_training_program(self, program: ProgramSpec) -> None:
        """Add a training program (kind ``training_program``): the training step's Task lists it, and its ``entry``
        (``"package.module:attr"``, a loop or a runner as ``kind`` says) is imported when a step runs it."""
        self._require_kind("training_program")
        self._add(PROGRAMS, program.name, program)
        self._note("training_program", program)

    def register_training_backend(self, backend: Backend) -> None:
        """Add a way to build and train models (kind ``training_backend``): its ``trainer`` (``"package.module:function"``)
        is imported when a step trains one of its tasks on one of its data types."""
        self._require_kind("training_backend")
        self._add(BACKENDS, backend.name, backend)
        self._note("training_backend", backend)

    def register_finetuning_method(self, method: FinetuningMethod) -> None:
        """Add a way to learn from the dataset (kind ``finetuning``): the Fine-tuning step's Method lists it, and its
        ``trainer`` (``"package.module:function"``) is imported when a step runs it."""
        self._require_kind("finetuning")
        self._add(METHODS, method.id, method)
        self._note("finetuning_method", method)

    def register_finetuning_strategy(self, strategy: Strategy) -> None:
        """Add a choice of what trains (kind ``finetuning``): the Fine-tuning step's Strategy lists it."""
        self._require_kind("finetuning")
        self._add(STRATEGIES, strategy.id, strategy)
        self._note("finetuning_strategy", strategy)

    def register_optimization(self, method: OptimizationMethod) -> None:
        """Add an optimization method (kind ``optimization``): the Optimization step lists it after the built-in ones
        and runs it on the models it says it supports."""
        self._require_kind("optimization")
        from backend.core.engines.ml.optimization.optimize import SUPPORTED

        if method.id in SUPPORTED:
            raise PluginError(f"optimization {method.id!r} is built in")
        self._add(OPTIMIZATIONS, method.id, method)
        self._note("optimization", method)

    def register_evaluator(self, evaluator: Evaluator) -> None:
        """Add an evaluator (kind ``evaluator``): the Evaluation step runs it on the models its ``accepts`` takes, in
        place of the built-in evaluations."""
        self._require_kind("evaluator")
        self._add(EVALUATORS, evaluator.id, evaluator)
        self._note("evaluator", evaluator)

    def register_judge(self, judge: JudgeSpec) -> None:
        """Add a judge (kind ``evaluator``, plugin API 2.11): how the Evaluation step has a language model rate
        answers."""
        self._require_kind("evaluator")
        self._add(JUDGES, judge.id, judge)
        self._note("judge", judge)

    def register_benchmark(self, benchmark: Benchmark) -> None:
        """Add a benchmark suite (kind ``evaluator``, plugin API 2.11) the Evaluation step can run on a language
        model."""
        self._require_kind("evaluator")
        self._add(BENCHMARKS, benchmark.id, benchmark)
        self._note("benchmark", benchmark)

    def register_content(
        self,
        *,
        pipeline_templates: Sequence[TemplateDef] = (),
        graph_templates: Sequence[dict[str, Any]] = (),
        samples: Sequence[Sample] = (),
        guides: Sequence[Guide] = (),
        modality_labels: Mapping[str, str] | None = None,
    ) -> None:
        """Add pipeline templates, Model Studio graph templates, samples and guided projects (kind ``content``). Ids
        must be new; a pipeline template must pass the built-in templates' checks; a sample may name the plugin's own
        templates. ``modality_labels`` adds template gallery groups (id to label) the plugin's templates use."""
        self._require_kind("content")
        from backend.core.features.plugins.content import ContentError, add_content

        try:
            self._undo.append(add_content(pipeline_templates, graph_templates, samples, guides, modality_labels))
        except ContentError as exc:
            raise PluginError(str(exc)) from exc
        self._note("pipeline_template", *pipeline_templates)
        self._note("graph_template", *graph_templates)
        self._note("sample", *samples)
        self._note("guide", *(g.sample for g in guides))

    def register_stage(self, stage: PluginStage) -> None:
        """Add a pipeline stage (kind ``stage``): the builder lists it under "From plugins" with the fields it declares,
        and its steps run on the ``plugin_stage`` handler. Its id must not be a built-in stage's."""
        self._require_kind("stage")
        from backend.core.pipeline.engine.job_builder import BUILDERS
        from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGES, check_stage
        from backend.core.pipeline.engine.rerun import STAGE_NODE_TYPES

        if stage.id in BUILDERS or stage.id in STAGE_NODE_TYPES:
            raise PluginError(f"pipeline stage {stage.id!r} is built in")
        problems = check_stage(stage)
        if problems:
            raise PluginError(f"pipeline stage {stage.id!r}: {'; '.join(problems)}")
        self._add(PLUGIN_STAGES, stage.id, stage)
        self._note("stage", stage)

    def register_environment(self, spec: EnvironmentSpec) -> None:
        """Add an environment for policies (kind ``environment``): stages and programs find it by id, and
        ``environment_options()`` lists it for a stage's select field."""
        self._require_kind("environment")
        self._add(ENVIRONMENTS, spec.id, spec)
        self._note("environment", spec)

    def register_execution_backend(self, backend: ExecutionBackend) -> None:
        """Add a way to run steps (kind ``execution_backend``): ``ORCHESTRATION_BACKEND`` chooses it by id, the settings
        and Compute screens list it. A built-in id is refused."""
        self._require_kind("execution_backend")
        self._add_backend(EXECUTION_BACKENDS, BUILT_IN_EXECUTION, "execution backend", backend.id, backend)
        self._note("execution_backend", backend)

    def register_storage_backend(self, backend: StorageBackend) -> None:
        """Add an artifact store (kind ``storage_backend``): ``ARTIFACT_STORE`` chooses it by id. A built-in id is
        refused."""
        self._require_kind("storage_backend")
        self._add_backend(STORAGE_BACKENDS, BUILT_IN_STORAGE, "storage backend", backend.id, backend)
        self._note("storage_backend", backend)

    def register_connector(self, hub: DatasetHub) -> None:
        """Add a dataset hub (kind ``connector``) to the Data sources screen: search, details and import go to the
        hub's connector (see ``plugins/modelwright-hubs``)."""
        self._require_kind("connector")
        self._add_undo(lambda: add_hub(hub), f"data source {hub.id!r}")
        self._note("connector", hub)

    def register_feature(self, feature: Feature) -> None:
        """Provide the work behind a screen of the core (kind ``feature``): its service, which the core's routes call, and
        the functions of its jobs. The core names the features it has routes for (``core/platform/features.py``)."""
        self._require_kind("feature")
        self._add_undo(lambda: add_feature(feature), f"feature {feature.id!r}")
        self._note("feature", feature)

    def register_tracker(self, tracker: Tracker) -> None:
        """Copy finished runs to another tool (kind ``tracker``): the platform hands every run that ended to it."""
        self._require_kind("tracker")
        self._add_undo(lambda: add_tracker(tracker), f"tracker {tracker.id!r}")
        self._note("tracker", tracker)

    def register_serving_runtime(self, runtime: ServingRuntime) -> None:
        """Add a model server the Deployment step can use (kind ``serving_runtime``): its image is built and run like the
        built-in ones. The process that builds images (the deploy runner, when there is one) needs the plugin too."""
        self._require_kind("serving_runtime")
        self._add_undo(lambda: register_runtime(runtime), f"serving runtime {runtime.id!r}")
        self._note("serving_runtime", runtime)

    def register_metric(self, metric: Metric) -> None:
        """Add an evaluation metric (kind ``metric``): computed for the tasks it names, labelled in reports, and
        ranked by its direction. A built-in metric id is refused."""
        self._require_kind("metric")
        self._add_undo(lambda: add_metric(metric), f"metric {metric.id!r}")
        self._note("metric", metric)

    def _note(self, kind: str, *entries: object) -> None:
        """Remember the names of what was registered, for the Plugins screen."""
        if entries:
            self.added.setdefault(kind, []).extend(_name_of(entry) for entry in entries)

    def _add_undo(self, add: Callable[[], Callable[[], None]], what: str) -> None:
        try:
            undo = add()
        except ValueError as exc:
            raise PluginError(f"{what}: {exc}") from exc
        self._undo.append(undo)

    def _add_backend[B](self, table: dict[str, B], built_in: tuple[str, ...], what: str, key: str, entry: B) -> None:
        if key in built_in or key in table:
            raise PluginError(f"{what} {key!r} is already registered")
        table[key] = entry

        def undo() -> None:
            table.pop(key, None)

        self._undo.append(undo)

    def rollback(self) -> None:
        """Undo everything registered so far, newest first."""
        while self._undo:
            self._undo.pop()()
        self.added.clear()

    def _add[T](self, registry: Registry[T], name: str, entry: T) -> None:
        """Register in one of the shared registries, refusing a name in use (a built-in one included)."""
        if name in registry:
            raise PluginError(f"{registry.kind} {name!r} is already registered")
        registry.register(name, entry)
        self._undo.append(lambda: registry.unregister(name))

    def _require_kind(self, kind: str) -> None:
        if kind not in self._kinds:
            raise PluginError(f"the manifest of {self.plugin_id!r} does not declare the kind {kind!r}")
