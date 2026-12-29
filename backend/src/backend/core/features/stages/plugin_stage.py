"""Run a step of a stage a plugin adds (D27 §5): the stage is looked up by the id its job carries, its settings are
checked by its config model again, and its ``run`` gets a fresh output folder and the step's progress and controls."""

import logging
from typing import Any

from backend.common.job_models import PluginStageJob
from backend.core.engines.ml.registry import UnknownEntryError
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.features.plugins import ensure_plugins_loaded
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler
from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGES, StageContext
from backend.core.pipeline.engine.viewers import ViewerError, check_views
from backend.core.platform.config import settings
from backend.core.platform.storage.step_artifacts import PRODUCED_KEY
from backend.core.tenancy.projects import job_project, project_output_path

logger = logging.getLogger(__name__)


class PluginStageError(ValueError):
    """The stage is not available here, or its run broke the stage contract."""


class PluginStageHandler(BaseHandler[PluginStageJob]):
    async def execute(self, job: PluginStageJob) -> dict[str, Any]:
        await self._mark_started(job)
        c = job.config
        try:
            if c.stage not in PLUGIN_STAGES:
                ensure_plugins_loaded()  # on a pipeline worker: plugins register their stages when they load
            try:
                stage = PLUGIN_STAGES.get(c.stage)
            except UnknownEntryError:
                raise PluginStageError(
                    f"The stage {c.stage!r} comes from a plugin that is not installed or enabled here"
                ) from None
            config = stage.config.model_validate(c.settings)
            project = job_project(job)
            out_dir = project_output_path(settings.DATA_STORAGE_PATH, f"stages/{c.stage}", project, str(job.job_id))
            out_dir = out_dir.resolve()
            execution_id = str(job.execution_id) if job.execution_id else None
            out_dir.mkdir(parents=True, exist_ok=True)
            control = self._control_for(job)
            result: dict[str, Any] = await self._run_with_progress(
                job,
                lambda report: stage.run(
                    config,
                    StageContext(out_dir, RunHooks(report=lambda p, m, x: report(p, m, x), control=control), project, execution_id),
                ),
            )
            artifacts = result.pop("artifacts", None)
            if not isinstance(artifacts, dict) or not all(isinstance(v, str) for v in artifacts.values()):
                raise PluginStageError(f"The {stage.name} stage returned no artifacts mapping (kind -> path)")
            # Each output under its kind, and the kinds under PRODUCED_KEY: "artifacts" is where the artifact store
            # records its uploaded copies (with_artifacts), so the plugin's mapping must not live there.
            for kind, path in artifacts.items():
                result[kind] = path
            result[PRODUCED_KEY] = sorted(artifacts)
            if "views" in result:  # what the Runs screen shows, with the core's viewers (D27 §6)
                try:
                    result["views"] = check_views(result["views"], out_dir)
                except ViewerError as exc:
                    raise PluginStageError(f"The {stage.name} stage returned views that cannot be shown: {exc}") from exc
            result.setdefault("summary", f"{stage.name}: {', '.join(sorted(artifacts)) or 'done'}")
            result.update({"success": True, "stage": c.stage, "output_dir": str(out_dir)})
            job.result = result
            await self._mark_completed(job, result)
            return result
        except Exception as e:
            logger.error("Plugin stage %s failed: %s", c.stage, e)
            await self._mark_failed(job, str(e))
            raise
