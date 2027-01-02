"""Typed jobs for pipeline steps that arrive as plain settings (ISS-0191).

The Builder creates one typed job per stage first (``/training/add``, ``/deployment/add``, ...) and sends each
``job_id`` with the run. A run started by the backend from a pipeline document (a saved pipeline, a recipe, a sweep
trial, an automation) has only each step's type and settings. This module makes the same job the stage's own route
would: the settings go to the stage's config model, and training and fine-tuning split off their model and dataset
parts the way the frontend does (``createTrainingJob`` and ``createFinetuningJob`` in ``services/api.jsx``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from backend.common.job_models import BaseJob, JobFactory, PluginStageJob
from backend.core.engines.data_collection.config import DataCollectionConfig
from backend.core.engines.datasets.config import DatasetConfig
from backend.core.engines.datasets.data_job_configs import WaitForLabelsConfig
from backend.core.engines.datasets.pipeline_build_config import DataPipelineBuildConfig
from backend.core.engines.ml.evaluation.config import EvaluationConfig
from backend.core.engines.ml.hub_config import DatasetPublishConfig
from backend.core.engines.ml.inference.config import BatchInferenceConfig
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from backend.core.engines.ml.modalities.text.preprocessing_config import PreprocessingConfig
from backend.core.engines.ml.modalities.text.tokenization_config import TokenizationConfig
from backend.core.engines.ml.optimization.config import OptimizationConfig
from backend.core.engines.ml.serving.config import DeploymentConfig
from backend.core.engines.ml.serving.release_config import ReleaseConfig
from backend.core.engines.ml.serving.runtimes import RuntimeSettingsError, runtime_arguments
from backend.core.engines.ml.training.config import TrainingConfig
from backend.core.engines.ml.training.finetuning_config import FinetuningConfig
from backend.core.engines.model_studio.config import ModelGraphStageConfig
from backend.core.engines.runs.plugin_stage_config import PluginStageConfig, PluginStageInput
from backend.core.models.config import ModelConfig
from backend.core.pipeline.engine.artifact_resolver import FORM_NAMES
from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGES

Settings = dict[str, Any]


def _only(settings: Settings, *keys: str) -> Settings:
    """The given settings that are present (a missing one keeps the config model's default)."""
    return {k: settings[k] for k in keys if settings.get(k) not in (None, "")}


def _training(settings: Settings) -> BaseJob:
    return JobFactory.create_training_job(
        training_config=TrainingConfig.model_validate(settings),
        model_config=ModelConfig.model_validate(_only(settings, "model_type", "model_name")),
        dataset_config=DatasetConfig.model_validate(_only(settings, "dataset_path", "task_type")),
    )


def _with_job_names(stage: str, settings: Settings) -> Settings:
    """The settings with the inputs whose form field has another name (``FORM_NAMES``) under the job's name too."""
    names = FORM_NAMES.get(stage, {})
    return {**settings, **{job: settings[form] for form, job in names.items() if settings.get(form)}}


def _finetuning(settings: Settings) -> BaseJob:
    base = _only(settings, "model_type", "model_name", "model_path")
    data = _only(settings, "dataset_path", "task", "task_type")
    return JobFactory.create_finetuning_job(
        finetune_config=FinetuningConfig.model_validate(settings),
        base_model_config=ModelConfig.model_validate(base),
        dataset_config=DatasetConfig.model_validate(data),
    )


def _single(create: Callable[..., BaseJob], keyword: str, config: type[Any]) -> Callable[[Settings], BaseJob]:
    """A builder for a stage whose job has just one config."""

    def build(settings: Settings) -> BaseJob:
        return create(**{keyword: config.model_validate(settings)})

    return build


def _deployment(settings: Settings) -> BaseJob:
    config = DeploymentConfig.model_validate(settings)
    runtime_arguments(config)  # refuses settings its model server cannot run with, before the steps in front of it run
    return JobFactory.create_deployment_job(deployment_config=config)


# Stage id (the step's ``type`` in a pipeline document) -> how its job is made.
BUILDERS: dict[str, Callable[[Settings], BaseJob]] = {
    "data_collection": _single(JobFactory.create_data_collection_job, "data_collection_config", DataCollectionConfig),
    "preprocessing": _single(JobFactory.create_preprocessing_job, "preprocessing_config", PreprocessingConfig),
    "tokenization": _single(JobFactory.create_tokenization_job, "tokenization_config", TokenizationConfig),
    "featurize": _single(JobFactory.create_featurize_job, "featurize_config", FeaturizeConfig),
    "training": _training,
    "finetuning": _finetuning,
    "evaluation": _single(JobFactory.create_evaluation_job, "evaluation_config", EvaluationConfig),
    "optimization": _single(JobFactory.create_optimization_job, "optimization_config", OptimizationConfig),
    "deployment": _deployment,
    "batch_inference": _single(JobFactory.create_batch_inference_job, "batch_inference_config", BatchInferenceConfig),
    "model_graph": _single(JobFactory.create_model_graph_job, "model_graph_config", ModelGraphStageConfig),
    "release": _single(JobFactory.create_release_job, "release_config", ReleaseConfig),
    "dataset_publish": _single(
        JobFactory.create_dataset_publish_job, "dataset_publish_config", DatasetPublishConfig
    ),
    "wait_for_labels": _single(
        JobFactory.create_wait_for_labels_job, "wait_for_labels_config", WaitForLabelsConfig
    ),
    "data_pipeline": _single(JobFactory.create_data_pipeline_job, "data_pipeline_config", DataPipelineBuildConfig),
}


def _plugin_stage(stage_id: str) -> Callable[[Settings], BaseJob]:
    """A builder for a step of a plugin's stage: its settings checked by the stage's config, its inputs copied in."""
    stage = PLUGIN_STAGES.get(stage_id)

    def build(settings: Settings) -> BaseJob:
        own = {k: v for k, v in settings.items() if k in stage.config.model_fields}
        checked = stage.config.model_validate(own).model_dump(mode="json")
        inputs = [PluginStageInput(field=i.field, kind=i.kind, required=i.required) for i in stage.inputs]
        return PluginStageJob(config=PluginStageConfig(stage=stage_id, settings=checked, inputs=inputs))

    return build


class StepSettingsError(ValueError):
    """A step's settings do not fit its stage's config; ``problems`` holds each (field, message)."""

    def __init__(self, step: str, problems: list[tuple[str, str]]) -> None:
        self.step = step
        self.problems = problems
        listed = "; ".join(f"{field}: {message}" for field, message in problems)
        super().__init__(f"Step {step!r} has invalid settings: {listed}")


def build_job(stage: str, settings: Settings | None, name: str = "") -> BaseJob | None:
    """The typed job of a step, or None for a stage type this module does not know (a custom node).

    Raises StepSettingsError (a ValueError) with the step's name and the invalid settings when they do not fit the
    stage's config.
    """
    builder = BUILDERS.get(stage)
    if builder is None:
        builder = _plugin_stage(stage) if stage in PLUGIN_STAGES else None
    if builder is None:
        return None
    try:
        return builder(_with_job_names(stage, settings or {}))
    except ValidationError as exc:
        problems = [(".".join(str(p) for p in e["loc"]), e["msg"]) for e in exc.errors()]
        raise StepSettingsError(name or stage, problems) from exc
    except RuntimeSettingsError as exc:
        raise StepSettingsError(name or stage, [(exc.field, str(exc))]) from exc
