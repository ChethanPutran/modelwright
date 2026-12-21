"""Training recipes: request -> recipe store, and a recipe -> a training pipeline run through the orchestrator."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from backend.common.enums import JobPriority
from backend.core.engines.datasets.store import DatasetError
from backend.core.engines.model_studio.store import GraphNotFoundError
from backend.core.features.training import estimate, recipes
from backend.core.features.training.recipes import RecipeError, RecipeStore
from backend.core.platform.config import settings as app_settings

logger = logging.getLogger(__name__)

TRAIN_NODE_ID = "train"
EVALUATE_NODE_ID = "evaluate"


class RecipeController:
    def __init__(self, store: RecipeStore | None = None) -> None:
        self.store = store or RecipeStore(app_settings.MODEL_STORAGE_PATH / "recipes")

    # ------------------------------------------------------------ bindings

    @staticmethod
    def _dataset(dataset_id: str, project_id: str) -> dict[str, Any]:
        from backend.api.routes.datasets import get_dataset_controller
        from backend.core.tenancy.projects import project_of

        store = get_dataset_controller().store
        try:
            meta = store.get(dataset_id)
        except DatasetError as exc:
            raise RecipeError(f"Unknown dataset {dataset_id!r}") from exc
        if project_of(meta) != project_id:
            raise RecipeError(f"Unknown dataset {dataset_id!r}")
        version = next((m.get("version") for m in store.list(project_id) if m["id"] == dataset_id), None)
        return {**meta, "version": version}

    @staticmethod
    def _graph(graph_id: str, project_id: str) -> dict[str, Any]:
        from backend.api.routes.model_studio import get_model_studio_controller

        store = get_model_studio_controller().store
        try:
            if store.project(graph_id) != project_id:
                raise RecipeError(f"Model graph {graph_id!r} is not in this project")
            graph: dict[str, Any] = store.get(graph_id)
        except GraphNotFoundError as exc:
            raise RecipeError(f"Unknown model graph {graph_id!r}") from exc
        return graph

    def _bindings(self, body: dict[str, Any], project_id: str) -> dict[str, Any]:
        """The write's bindings, checked: the dataset and graph exist in the project, a given version matches."""
        bindings = {k: body.get(k) for k in recipes.BINDING_FIELDS}
        if bindings["dataset_id"]:
            dataset = self._dataset(bindings["dataset_id"], project_id)
            wanted = bindings["dataset_version"]
            if wanted and wanted != dataset.get("version"):
                raise RecipeError(
                    f"Dataset {bindings['dataset_id']} is version {dataset.get('version')}, not {wanted}; "
                    "each upload is its own version, so bind the upload of the version you want"
                )
            bindings["dataset_version"] = dataset.get("version")
        elif bindings["dataset_version"]:
            raise RecipeError("dataset_version needs a dataset_id")
        if bindings["model_graph_id"]:
            self._graph(bindings["model_graph_id"], project_id)
        return bindings

    @staticmethod
    def _settings(body: dict[str, Any], current: dict[str, Any] | None) -> dict[str, Any]:
        if body.get("settings") is not None and body.get("yaml") is not None:
            raise RecipeError("Send either settings or yaml, not both")
        if body.get("yaml") is not None:
            return recipes.validate_settings(recipes.settings_from_yaml(str(body["yaml"])))
        if body.get("settings") is not None:
            return recipes.validate_settings(dict(body["settings"]))
        return dict(current or {})

    @staticmethod
    def _stages(body: dict[str, Any]) -> dict[str, Any] | None:
        """The write's per-stage settings, validated; ``None`` when the write does not carry them (keep the stored)."""
        if body.get("stages") is None:
            return None
        return recipes.validate_stages(dict(body["stages"]))

    # ------------------------------------------------------------ views

    def view(self, record: dict[str, Any]) -> dict[str, Any]:
        """A stored recipe as the ``Recipe`` contract: names of its bindings, YAML and edits since the last run."""
        graph_name = None
        if record.get("model_graph_id"):
            try:
                graph_name = self._graph(record["model_graph_id"], record["project_id"])["name"]
            except RecipeError:
                graph_name = None  # deleted since: the id is still shown
        dataset_name = None
        if record.get("dataset_id"):
            try:
                dataset_name = self._dataset(record["dataset_id"], record["project_id"])["name"]
            except RecipeError:
                dataset_name = None
        runs = record.get("runs") or []
        return {
            "id": record["id"],
            "name": record["name"],
            "revision": record["revision"],
            "current_revision": record.get("current_revision", record["revision"]),
            "revisions": recipes.revision_list(record),
            "sha256": record["sha256"],
            "model_graph_id": record.get("model_graph_id"),
            "model_graph_name": graph_name,
            "graph_revision": record.get("graph_revision"),
            "model_name": record.get("model_name"),
            "dataset_id": record.get("dataset_id"),
            "dataset_name": dataset_name,
            "dataset_version": record.get("dataset_version"),
            "settings": record.get("settings") or {},
            "stages": record.get("stages") or {},
            "yaml": recipes.settings_yaml(record.get("settings") or {}),
            "edits_since_last_run": recipes.edits_since_last_run(record),
            "last_execution_id": runs[-1]["execution_id"] if runs else None,
            "updated_at": record["updated_at"],
        }

    # ------------------------------------------------------------ operations

    async def list_recipes(self, project_id: str) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.store.list, project_id)

    async def get(self, recipe_id: str, project_id: str, revision: str | None = None) -> dict[str, Any]:
        """The recipe, or as it was at ``revision`` (empty or "latest" = now); ``RecipeError`` for an unknown one."""
        record = await asyncio.to_thread(self.store.get_revision, recipe_id, project_id, revision)
        return await asyncio.to_thread(self.view, record)

    async def create(self, body: dict[str, Any], project_id: str) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            bindings = self._bindings(body, project_id)
            settings = self._with_dataset_target(self._settings(body, None), bindings, project_id)
            record = self.store.create(str(body["name"]), settings, bindings, project_id, self._stages(body) or {})
            return self.view(record)

        return await asyncio.to_thread(work)

    async def create_from_pipeline(self, name: str, pipeline_id: str, project_id: str) -> dict[str, Any]:
        """A recipe seeded from a saved pipeline (``from_pipeline``); ``DefinitionNotFoundError`` for an unknown one."""
        from backend.api.routes.datasets import get_dataset_controller
        from backend.core.features.training.from_pipeline import recipe_parts
        from backend.core.features.workspace.store import get_workspace_store

        saved = await get_workspace_store().get_definition(project_id, pipeline_id)
        store = get_dataset_controller().store

        def work() -> dict[str, Any]:
            parts, notes = recipe_parts(saved["document"], store.find_by_path)
            for note in notes:
                logger.info("Recipe from pipeline %s: %s", pipeline_id, note)
            bindings = self._bindings(parts["bindings"], project_id)
            settings = self._with_dataset_target(parts["settings"], bindings, project_id)
            record = self.store.create(name, settings, bindings, project_id, recipes.validate_stages(parts["stages"]))
            return self.view(record)

        return await asyncio.to_thread(work)

    def _with_dataset_target(
        self, settings: dict[str, Any], bindings: dict[str, Any], project_id: str
    ) -> dict[str, Any]:
        """A graph recipe asks for the task and target column the dataset already names (its target setting): fill them
        in when the recipe leaves them unset, so they are not asked twice."""
        if not (bindings.get("model_graph_id") and bindings.get("dataset_id")):
            return settings
        target = self._dataset(bindings["dataset_id"], project_id).get("target") or {}
        filled = dict(settings)
        if target.get("column"):
            filled.setdefault("target_column", target["column"])
        if target.get("task") in ("classification", "regression"):
            filled.setdefault("graph_task", target["task"])
        return filled

    async def save(self, recipe_id: str, body: dict[str, Any], project_id: str) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            current = self.store.get(recipe_id, project_id)
            settings = self._settings(body, current.get("settings"))
            record = self.store.save(
                recipe_id, project_id, str(body["name"]), settings, self._bindings(body, project_id), self._stages(body)
            )
            return self.view(record)

        return await asyncio.to_thread(work)

    async def check(self, recipe_id: str, project_id: str, pipeline_id: str) -> dict[str, Any]:
        """The recipe checked against a saved pipeline (D22 §4.4); DefinitionNotFoundError for an unknown pipeline."""
        from backend.core.features.training.recipe_check import check_recipe
        from backend.core.features.workspace.store import get_workspace_store

        record = await self.get(recipe_id, project_id)
        saved = await get_workspace_store().get_definition(project_id, pipeline_id)
        return check_recipe(record, saved["document"], saved["revision"])

    async def tidy(self, recipe_id: str, project_id: str) -> dict[str, Any]:
        """Save a new revision without the settings the training stage no longer accepts (D22 §4.4 "update"). It keeps
        every other setting and the bindings; nothing is saved when nothing is orphaned."""

        def work() -> dict[str, Any]:
            current = self.store.get(recipe_id, project_id)
            keep = recipes.setting_keys()
            settings = dict(current.get("settings") or {})
            kept = {k: v for k, v in settings.items() if k in keep}
            stages: dict[str, Any] = {}
            for stage, held in (current.get("stages") or {}).items():
                try:
                    accepted = {f["key"] for f in recipes.stage_fields(recipes.split_stage_key(stage)[0])}
                except RecipeError:
                    continue  # the stage is gone: its settings go with it
                if kept_stage := {k: v for k, v in held.items() if k in accepted}:
                    stages[stage] = kept_stage
            if kept == settings and stages == (current.get("stages") or {}):
                return self.view(current)
            record = self.store.save(
                recipe_id, project_id, str(current["name"]), recipes.validate_settings(kept),
                {k: current.get(k) for k in recipes.BINDING_FIELDS},  # as stored: tidying never rebinds
                stages,
            )
            return self.view(record)

        return await asyncio.to_thread(work)

    async def delete(self, recipe_id: str, project_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(self.store.delete, recipe_id, project_id)

    async def form(self, recipe_id: str, project_id: str, revision: str | None = None) -> list[dict[str, Any]]:
        record = await asyncio.to_thread(self.store.get_revision, recipe_id, project_id, revision)
        return await asyncio.to_thread(
            recipes.recipe_form, record.get("settings") or {}, bool(record.get("model_graph_id"))
        )

    def config_of(self, record: dict[str, Any]) -> dict[str, Any]:
        """The training step's settings of a recipe revision: its settings with its model and dataset bindings. The one
        place a recipe becomes a step's configuration (recipe Run, sweeps and a canvas stage that names a recipe)."""
        config: dict[str, Any] = dict(record.get("settings") or {})
        if record.get("model_graph_id"):
            config["model_graph"] = record["model_graph_id"]
            config.setdefault("model_type", "graph")  # bound to a graph: train it, not a default text model (ISS-0250)
            if record.get("graph_revision"):
                config["graph_revision"] = record["graph_revision"]
        if record.get("model_name"):
            config["model_name"] = record["model_name"]
        if record.get("dataset_id"):
            config["dataset_path"] = self._dataset(record["dataset_id"], record["project_id"])["path"]
        return config

    def resolve_stage(
        self, config: dict[str, Any], project_id: str, has_upstream: bool, stage_type: str = recipes.TRAINING_STAGE,
        node_id: str = "",
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """A canvas training step's config with its recipe applied (D22 §4.3), and the binding to record on the run.

        ``config["recipe"]`` names the recipe and ``config["recipe_revision"]`` is "latest" or a revision number; both
        are looked up now, at run start. The recipe's settings and bindings replace the step's own values for the keys
        it holds, except that a dataset wired from an upstream step (``has_upstream``) wins over the recipe's bound
        dataset. The resolved revision is written back so a re-run of the stored document repeats it exactly.
        Raises ``RecipeError`` for an unknown recipe or revision.

        Any other stage (``stage_type``) takes the recipe's settings for that stage (``stages[stage_type]``, D22 §4.1)
        the same way, without bindings; a recipe with none for the stage leaves the step as it is and records no binding.
        """
        recipe_id = str(config.get("recipe") or "").strip()
        if not recipe_id:
            return config, None
        requested = str(config.get("recipe_revision") or "latest").strip() or "latest"
        try:
            record = self.store.get_revision(recipe_id, project_id, requested)
        except recipes.RecipeNotFoundError as exc:
            raise RecipeError(f"Unknown recipe {recipe_id!r}") from exc
        if stage_type != recipes.TRAINING_STAGE:
            entries = record.get("stages") or {}
            # The entry for the stage type, then the one for this step (``stage@node_id``): the step's own wins.
            held = {**(entries.get(stage_type) or {}), **(entries.get(f"{stage_type}@{node_id}") or {} if node_id else {})}
            if not held:
                return config, None
            overrides = config.get("recipe_overrides")
            resolved = {
                **{k: v for k, v in config.items() if k != "recipe_overrides"},
                **held,
                **(overrides if isinstance(overrides, dict) else {}),
                "recipe": recipe_id,
                "recipe_revision": str(record["revision"]),
            }
            return resolved, {"id": recipe_id, "revision": int(record["revision"]), "requested": requested}
        from_recipe = self.config_of(record)
        if has_upstream and not config.get("dataset_path"):
            from_recipe.pop("dataset_path", None)
        overrides = config.get("recipe_overrides")  # a sweep trial's values: they beat the recipe for those keys
        resolved = {
            **{k: v for k, v in config.items() if k != "recipe_overrides"},
            **from_recipe,
            **(overrides if isinstance(overrides, dict) else {}),
            "recipe": recipe_id,
            "recipe_revision": str(record["revision"]),
        }
        return resolved, {"id": recipe_id, "revision": int(record["revision"]), "requested": requested}

    def pipeline_json(self, record: dict[str, Any], evaluate: bool) -> dict[str, Any]:
        """A training pipeline from the recipe's current revision: a training step, and an evaluation of its model on
        the same dataset when ``evaluate``."""
        config = self.config_of(record)
        dataset_path = config.get("dataset_path")
        nodes = [{"id": TRAIN_NODE_ID, "name": "Train", "type": "training", "config": config}]
        edges = []
        if evaluate:
            nodes.append(
                {
                    "id": EVALUATE_NODE_ID,
                    "name": "Evaluate",
                    "type": "evaluation",
                    "config": {
                        **((record.get("stages") or {}).get("evaluation") or {}),
                        **((record.get("stages") or {}).get(f"evaluation@{EVALUATE_NODE_ID}") or {}),
                        **({"dataset_path": dataset_path} if dataset_path else {}),
                    },
                }
            )
            edges.append({"source": TRAIN_NODE_ID, "target": EVALUATE_NODE_ID})
        return {
            "name": record["name"],
            "description": f"Recipe {record['id']} revision {record['revision']}",
            "nodes": nodes,
            "edges": edges,
            # Recorded on the run (D22 §5). Recipes always run their newest revision today.
            "origin": {"recipe": {"id": record["id"], "revision": record["revision"], "requested": "latest"}},
        }

    async def run(self, recipe_id: str, project_id: str, evaluate: bool, user_id: str | None) -> str:
        """Start the recipe's training pipeline; returns the execution id and records the run on the recipe."""
        from backend.controllers.pipeline_controller import PipelineController
        from backend.dependencies import controller as controller_deps

        record = await asyncio.to_thread(self.store.get, recipe_id, project_id)
        if not record.get("dataset_id"):
            raise RecipeError("Bind a dataset to the recipe before running it")
        pipeline_json = await asyncio.to_thread(self.pipeline_json, record, evaluate)
        result = await PipelineController(controller_deps.get_orchestrator()).execute_pipeline_definition(
            pipeline_json=pipeline_json, user_id=user_id, priority=JobPriority.NORMAL, project_id=project_id
        )
        execution_id = str(result["execution_id"])
        await asyncio.to_thread(self.store.add_run, recipe_id, project_id, execution_id)
        logger.info("Started run %s from recipe %s revision %s", execution_id, recipe_id, record["revision"])
        return execution_id

    def _model_size(self, record: dict[str, Any], settings: dict[str, Any]) -> estimate.ModelSize | None:
        """The bound graph's size from the validator, or the language model's from its config."""
        if record.get("model_graph_id"):
            from backend.core.engines.model_studio.mgir import ModelPackage
            from backend.core.engines.model_studio.validator import analyze, report

            graph = self._graph(record["model_graph_id"], record["project_id"])
            package = graph["package"]
            if record.get("graph_revision"):
                from backend.api.routes.model_studio import get_model_studio_controller

                store = get_model_studio_controller().store
                try:
                    package = store.revision(record["model_graph_id"], record["graph_revision"])
                except GraphNotFoundError as exc:
                    raise RecipeError(f"Graph revision {record['graph_revision']} no longer exists") from exc
            return estimate.graph_size(report(analyze(ModelPackage.model_validate(package))))
        return estimate.lm_size(settings, record.get("model_name"))

    async def estimate(self, recipe_id: str, project_id: str, settings: dict[str, Any] | None) -> dict[str, Any]:
        """Formula estimate of the recipe on the machines that run steps; ``settings`` (unsaved form values) are
        laid over the saved revision's."""
        from backend.core.engines.ml.training.config import TrainingConfig
        from backend.core.pipeline.compute.service import machines as compute_machines
        from backend.dependencies import controller as controller_deps

        machines = await compute_machines(controller_deps.get_orchestrator())

        def work() -> dict[str, Any]:
            record = self.store.get(recipe_id, project_id)
            chosen = recipes.validate_settings({**(record.get("settings") or {}), **(settings or {})})
            full = {**TrainingConfig.model_validate(chosen).model_dump(), **chosen}
            if record.get("model_graph_id"):
                full["model_type"] = estimate.GRAPH
            dataset = self._dataset(record["dataset_id"], project_id)["path"] if record.get("dataset_id") else None
            size = self._model_size(record, full)
            samples = estimate.dataset_samples(dataset) if full.get("model_type") == estimate.GRAPH else None
            return estimate.estimate(full, size, samples, machines)

        return await asyncio.to_thread(work)

    async def origin_of(self, execution_id: str, project_id: str) -> dict[str, Any] | None:
        return await asyncio.to_thread(self.store.origin_of, execution_id, project_id)


_controller: RecipeController | None = None


def get_recipe_controller() -> RecipeController:
    global _controller  # one controller per process; settings are read on first use
    if _controller is None:
        _controller = RecipeController()
    return _controller
