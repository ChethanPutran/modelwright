"""Fine-tune a model (LoRA or full) on the dataset; LoRA adapters are merged before saving."""

import asyncio
import logging
from pathlib import Path
from typing import Any

from backend.common.job_models import FinetuningJob
from backend.core.engines.ml.modalities.text.trainer import (
    DEFAULT_CAUSAL_MODEL,
    LMTrainingParams,
    objective_for,
    train_language_model,
)
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.features.checkpoints.apply import apply_retention_logged
from backend.core.features.checkpoints.enforce import enforce_project_quota, project_policy
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler
from backend.core.pipeline.engine.metric_series import METRIC_SERIES_KEY
from backend.core.platform.config import settings
from backend.core.tenancy.projects import job_project, project_output_path

logger = logging.getLogger(__name__)

STRATEGIES = {"lora": "lora", "qlora": "lora", "full": "full", "full_finetune": "full"}


class FinetuningHandler(BaseHandler[FinetuningJob]):
    async def execute(self, job: FinetuningJob) -> dict[str, Any]:
        await self._mark_started(job)
        return await self._execute(job)

    async def _execute(self, job: FinetuningJob) -> dict[str, Any]:
        c = job.config
        try:
            dataset = job.dataset_config.dataset_path
            if not dataset:
                raise ValueError("No fine-tuning data: connect a preprocessing step or set the dataset")
            m = job.base_model_config
            base = (m.model_path or "").strip() or (m.model_name or "").strip()
            if base in ("", "default_model"):
                base = DEFAULT_CAUSAL_MODEL
            strategy = STRATEGIES.get((c.strategy_type or "lora").lower())
            if strategy is None:
                raise ValueError(f"Fine-tuning strategy {c.strategy_type!r} is not supported; use lora or full")
            out_dir = (Path(c.output_model_path) if c.output_model_path
                       else project_output_path(settings.MODEL_STORAGE_PATH, "finetuned", job_project(job), str(job.job_id))).resolve()
            # On the step, so a stopped run's checkpoints are found without its outputs (ISS-0220).
            c.output_model_path = str(out_dir)
            project_id = job_project(job)
            # The project's retention policy replaces the trainer's own rotation and end-of-run cleanup (ISS-0136).
            policy = await project_policy(project_id)
            series: list[dict[str, Any]] = job.metadata.setdefault(METRIC_SERIES_KEY, [])
            params = LMTrainingParams(
                dataset_path=dataset, output_dir=str(out_dir),
                objective=objective_for(m.model_type, c.task_type), init="pretrained", model_name=base,
                strategy=strategy, learning_rate=c.learning_rate, num_epochs=c.num_epochs,
                max_steps=c.max_steps, batch_size=c.batch_size, max_length=c.max_length,
                lora_r=c.lora_r, lora_alpha=c.lora_alpha, lora_dropout=c.lora_dropout,
                lora_target_modules=c.lora_target_modules or None, sample_prompts=c.sample_prompts, seed=c.seed,
                checkpoint_steps=c.checkpoint_steps,
                save_total_limit=None if policy.is_active else c.save_total_limit,
                keep_checkpoints=policy.is_active,
            )
            control = self._control_for(job)

            def on_checkpoint() -> None:
                if policy.is_active:
                    apply_retention_logged(out_dir, series, policy, keep_newest=True)

            result: dict[str, Any] = await self._run_with_progress(
                job, lambda report: train_language_model(
                    params, RunHooks(report=lambda p, msg, x: report(p, msg, x), control=control,
                                     checkpoint_saved=on_checkpoint)))
            if policy.is_active and not result.get("stopped_early"):
                await asyncio.to_thread(apply_retention_logged, out_dir, series, policy, False)
            await enforce_project_quota(project_id)
            mt = result["metrics"]
            result.update({"success": True, "dataset_path": dataset,
                           "summary": f"{strategy} fine-tune of {base}: train loss {mt['train_loss']}"
                                      + (f", validation perplexity {mt['eval_perplexity']}" if 'eval_perplexity' in mt else "")})
            c.output_model_path = result["model_path"]
            c.trainable_params = result["parameters"]["trainable"]
            c.metrics = mt
            job.result = result
            await self._mark_completed(job, result)
            return result
        except Exception as e:
            logger.error("Fine-tuning failed: %s", e)
            await self._mark_failed(job, str(e))
            raise
