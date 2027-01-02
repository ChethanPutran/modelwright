"""Train a language model (from scratch or continued from a pretrained one)."""

import asyncio
import logging
from pathlib import Path
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from backend.common.job_models import TrainingJob
from backend.core.engines.ml.backends import load_trainer
from backend.core.engines.ml.modalities import get_modality
from backend.core.engines.ml.modalities.image_text.vlm import VLMTrainingParams
from backend.core.engines.ml.modalities.text.trainer import LMTrainingParams, objective_for, train_language_model
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.tasks import check_task
from backend.core.engines.ml.training.assembled import Assembly, Choice, train_assembled
from backend.core.engines.ml.training.options import DistributedConfig, OptimExtras
from backend.core.engines.ml.training.programs import (
    LATENT_PROGRAMS,
    MULTIMODAL_PROGRAMS,
    TOKEN_PROGRAMS,
    ProgramParams,
    get_program,
    parse_options,
    run_program,
)
from backend.core.engines.model_studio.components import Component, scoped_components
from backend.core.engines.model_studio.custom_components import CustomComponentStore
from backend.core.engines.model_studio.custom_lowering import check_graph_execution, custom_ops, lower_registered
from backend.core.engines.model_studio.distillation import DistillSettings
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.pin import parse_graph_ref
from backend.core.engines.model_studio.store import ModelGraphStore
from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph
from backend.core.features.checkpoints import DEFAULT_POLICY, RetentionPolicy
from backend.core.features.checkpoints.apply import apply_retention
from backend.core.features.checkpoints.enforce import enforce_project_quota
from backend.core.features.checkpoints.store import get_project_settings_store
from backend.core.features.plugins import ensure_known, ensure_plugins_loaded
from backend.core.pipeline.engine.artifact_resolver import check_input_path
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler
from backend.core.pipeline.engine.metric_series import METRIC_SERIES_KEY
from backend.core.pipeline.engine.run_insights import LOWER_IS_BETTER, METRIC_LABELS
from backend.core.platform.config import settings
from backend.core.tenancy.projects import job_project, project_output_path

logger = logging.getLogger(__name__)

PLACEHOLDER_NAMES = {"", "default_model", "default", "none"}
GRAPH_MODEL_TYPE = "graph"  # a Model Studio graph instead of a language model
VLM_MODALITIES = ("image_text", "multimodal")  # data types the vision-language trainer reads
VLM_BACKEND = "hf-vlm"  # its trainer is in the modelwright-vision plugin
VLM_MODEL_TYPE = "vlm"  # a pretrained vision-language model, fine-tuned with LoRA on image-caption pairs (D24)
COMPONENTS_FAMILY = "components"  # assembled from pipeline components (D29 §5)


def _extras(c: Any) -> OptimExtras:
    return OptimExtras.model_validate({k: getattr(c, k) for k in OptimExtras.model_fields})


def _program_options(c: Any) -> dict[str, Any]:
    """The step's program settings; a tokenizer from the pipeline (``tokenizer_path``) reaches the language programs."""
    options = parse_options(c.program_options)
    if "tokenizer_path" in options:  # typed in the settings, so not checked by the artifact resolver
        check_input_path(str(options["tokenizer_path"]), "program_options tokenizer_path")
    elif getattr(c, "tokenizer_path", ""):
        options["tokenizer_path"] = c.tokenizer_path
    if c.graph_task in TOKEN_PROGRAMS and not c.latent_space:
        raise ValueError("Token generation works on the codes of a tokenizer; turn on 'Generate in a latent space'")
    if c.latent_space:
        if c.graph_task not in LATENT_PROGRAMS:
            raise ValueError(f"A latent space works with {' or '.join(LATENT_PROGRAMS)}, not with {c.graph_task}")
        if not c.autoencoder:
            raise ValueError("Generating in a latent space needs an autoencoder: train one with the VAE or tokenizer program first")
        options["autoencoder"] = c.autoencoder
        if c.graph_task in MULTIMODAL_PROGRAMS and c.second_autoencoder:
            options["second_autoencoder"] = c.second_autoencoder
    if getattr(c, "target_column", "") and "target_field" not in options:  # the records program's target
        options["target_field"] = c.target_column
    return options


def _distribution(c: Any) -> DistributedConfig:
    return DistributedConfig.model_validate({k: getattr(c, k) for k in DistributedConfig.model_fields})


def assembly_of(c: Any) -> Assembly:
    """The components the step chose, each with its settings; ValueError says what is missing."""
    if not c.data_source or not c.model_component or not c.loss_component:
        raise ValueError("Choose a source, a model and a loss for the components to train")
    chosen = [c.data_source, c.model_component, c.loss_component, *c.preprocess_components, *c.metric_components]
    chosen += [c.decode_component] if c.decode_component else []
    options: dict[str, dict[str, Any]] = {name: {} for name in chosen}
    for key, value in parse_options(c.component_options).items():
        name, dot, option = key.partition(".")
        if not dot or name not in options:
            raise ValueError(f"Component setting {key!r}: write component.option, for a component the step uses")
        if option.endswith("_path"):  # typed in the settings, so not checked by the artifact resolver
            check_input_path(str(value), f"component_options {key}")
        options[name][option] = value

    def choice(name: str) -> Choice:
        return Choice(name, options[name])

    return Assembly(
        source=choice(c.data_source), model=choice(c.model_component), loss=choice(c.loss_component),
        preprocess=[choice(n) for n in c.preprocess_components], metrics=[choice(n) for n in c.metric_components],
        decode=choice(c.decode_component) if c.decode_component else None,
        shuffle_buffer=c.shuffle_buffer,
    )


def _model_name(job: TrainingJob) -> str:
    m = job.train_model_config
    name = (m.model_path or m.model_name or "").strip()
    return "" if name.lower() in PLACEHOLDER_NAMES else name


def step_retention(c: Any) -> RetentionPolicy | None:
    """The step's own retention policy when it sets one (``checkpoint_retention="step"``), else None."""
    if c.checkpoint_retention != "step":
        return None
    if c.keep_best and c.keep_best_metric not in METRIC_LABELS:
        raise ValueError(f"Unknown checkpoint metric {c.keep_best_metric!r}; use one of {', '.join(METRIC_LABELS)}")
    return RetentionPolicy(
        keep_best=c.keep_best, metric=c.keep_best_metric,
        mode="min" if c.keep_best_metric in LOWER_IS_BETTER else "max", keep_last=c.keep_last,
    )


async def _retention_policy(job: TrainingJob) -> RetentionPolicy:
    """The step's retention policy, else its project's (the default when that cannot be read)."""
    own = step_retention(job.config)
    if own is not None:
        return own
    try:
        return await get_project_settings_store().retention(str(job.metadata.get("project_id") or "default"))
    except (SQLAlchemyError, OSError) as exc:
        logger.warning("Could not read the checkpoint retention policy; keeping the default: %s", exc)
        return DEFAULT_POLICY


class TrainingHandler(BaseHandler[TrainingJob]):
    async def execute(self, job: TrainingJob) -> dict[str, Any]:
        await self._mark_started(job)
        return await self._execute(job)

    async def _execute(self, job: TrainingJob) -> dict[str, Any]:
        c = job.config
        try:
            dataset = job.dataset_config.dataset_path
            if not dataset:
                raise ValueError("No training data: connect a preprocessing step or set dataset_path")
            ensure_known(c.modality, c.graph_task)  # on a pipeline worker: either may come from a plugin
            check_task(c.modality, c.learning_task)
            family = job.train_model_config.model_type
            if family == COMPONENTS_FAMILY:
                return await self._train_components(job, dataset)
            # A Model Studio graph reads pictures and texts as records; every other family needs the pretrained route.
            if family == VLM_MODEL_TYPE or (c.modality in VLM_MODALITIES and family != GRAPH_MODEL_TYPE):
                return await self._train_vlm(job, dataset)
            if c.modality != "text" and family != GRAPH_MODEL_TYPE:
                label = get_modality(c.modality).label
                raise ValueError(f"{label} data trains through a custom graph: set the model family to Custom graph")
            if family == GRAPH_MODEL_TYPE:
                return await self._train_graph(job, dataset)
            model_name = _model_name(job)
            init = c.init
            if init == "auto":
                init = "scratch" if (c.tokenizer_path and not model_name) else "pretrained"
            if init == "scratch" and not (c.tokenizer_path or model_name):
                raise ValueError("Training from scratch needs a tokenizer: add a tokenization step or a model name")
            out_dir = (Path(c.output_model_path) if c.output_model_path
                       else project_output_path(settings.MODEL_STORAGE_PATH, "training", job_project(job), str(job.job_id))).resolve()
            # On the step, so a stopped run's checkpoints are found without its outputs (ISS-0220).
            c.output_model_path = str(out_dir)
            # A project retention policy replaces the trainer's own rotation and end-of-run cleanup.
            policy = await _retention_policy(job)
            series: list[dict[str, Any]] = job.metadata.setdefault(METRIC_SERIES_KEY, [])
            params = LMTrainingParams(
                dataset_path=dataset, output_dir=str(out_dir),
                objective=objective_for(job.train_model_config.model_type, job.dataset_config.dataset_task_type),
                init=init, model_name=model_name, tokenizer_path=c.tokenizer_path or None,
                n_layer=c.n_layer, n_head=c.n_head, n_embd=c.n_embd,
                learning_rate=c.learning_rate, num_epochs=c.num_epochs, max_steps=c.max_steps,
                batch_size=c.batch_size, gradient_accumulation_steps=c.gradient_accumulation_steps,
                gradient_checkpointing=c.gradient_checkpointing,
                max_length=c.max_length, validation_split=c.validation_split,
                sample_prompts=c.sample_prompts, seed=c.seed,
                device="cpu" if c.device == "cpu" else "auto",
                weight_decay=c.weight_decay, warmup_ratio=c.warmup_ratio, optimizer=c.optimizer,
                scheduler=c.scheduler, grad_clip=c.grad_clip, mixed_precision=c.mixed_precision,
                early_stopping_patience=c.early_stopping_patience, checkpoint_steps=c.checkpoint_steps,
                target_metric=c.target_metric, target_op=c.target_op, target_value=c.target_value,
                save_total_limit=None if policy.is_active else c.save_total_limit,
                keep_checkpoints=policy.is_active, resume_from=c.resume_from or None, extras=_extras(c),
                distributed=_distribution(c),
            )
            control = self._control_for(job)

            def on_checkpoint() -> None:
                if policy.is_active:
                    _prune(out_dir, series, policy, keep_newest=True)

            result: dict[str, Any] = await self._run_with_progress(
                job, lambda report: train_language_model(
                    params, RunHooks(report=lambda p, m, x: report(p, m, x), control=control,
                                     checkpoint_saved=on_checkpoint)))
            if policy.is_active and not result.get("stopped_early"):
                await asyncio.to_thread(_prune, out_dir, series, policy, False)
            await enforce_project_quota(str(job.metadata.get("project_id") or "default"))
            m = result["metrics"]
            result.update({"success": True, "dataset_path": dataset,
                           "summary": f"{result['init']} {result['objective']} model, "
                                      f"{result['parameters']['total']:,} params, train loss {m['train_loss']}"
                                      + (f", validation perplexity {m['eval_perplexity']}" if 'eval_perplexity' in m else "")
                                      + _run_note(result)})
            c.output_model_path = result["model_path"]
            job.metrics = m
            job.result = result
            await self._mark_completed(job, result)
            return result
        except Exception as e:
            logger.error("Training failed: %s", e)
            await self._mark_failed(job, str(e))
            raise

    async def _train_vlm(self, job: TrainingJob, dataset: str) -> dict[str, Any]:
        """Fine-tune a pretrained vision-language model on an image-text dataset (the ``hf-vlm`` training backend)."""
        c = job.config
        if c.modality not in VLM_MODALITIES or job.train_model_config.model_type != VLM_MODEL_TYPE:
            raise ValueError("Vision-language models train on the Image and caption data type (or Image, audio and text parts): "
                             "set both the data type and the model family to the vision-language options")
        if not c.learning_task:
            c.learning_task = "image_captioning"
        ensure_plugins_loaded()  # on a pipeline worker: the trainer comes from a plugin
        train_vlm = load_trainer(VLM_BACKEND)
        model_name = _model_name(job)
        if not model_name:
            raise ValueError("Set the pretrained vision-language model (a Hub id or a local folder)")
        out_dir = (Path(c.output_model_path) if c.output_model_path
                   else project_output_path(settings.MODEL_STORAGE_PATH, "training", job_project(job), str(job.job_id))).resolve()
        c.output_model_path = str(out_dir)
        policy = await _retention_policy(job)
        series: list[dict[str, Any]] = job.metadata.setdefault(METRIC_SERIES_KEY, [])
        params = VLMTrainingParams(
            dataset_path=dataset, output_dir=str(out_dir), model_name=model_name, prompt=c.vlm_prompt,
            learning_rate=c.learning_rate, num_epochs=c.num_epochs, max_steps=c.max_steps, batch_size=c.batch_size,
            gradient_accumulation_steps=c.gradient_accumulation_steps, max_length=c.max_length,
            weight_decay=c.weight_decay, warmup_ratio=c.warmup_ratio, scheduler=c.scheduler, grad_clip=c.grad_clip,
            mixed_precision=c.mixed_precision, seed=c.seed, data_seed=c.data_seed, lora_r=c.lora_r, lora_alpha=c.lora_alpha,
            lora_dropout=c.lora_dropout, train_projector=c.train_projector, validation_split=c.validation_split,
            early_stopping_patience=c.early_stopping_patience, target_metric=c.target_metric, target_op=c.target_op,
            target_value=c.target_value, checkpoint_steps=c.checkpoint_steps,
            save_total_limit=None if policy.is_active else c.save_total_limit, keep_checkpoints=policy.is_active,
            resume_from=c.resume_from or None, device="cpu" if c.device == "cpu" else "auto",
            distributed=_distribution(c),
        )
        control = self._control_for(job)

        def on_checkpoint() -> None:
            if policy.is_active:
                _prune(out_dir, series, policy, keep_newest=True)

        result: dict[str, Any] = await self._run_with_progress(
            job, lambda report: train_vlm(
                params, RunHooks(report=lambda p, m, x: report(p, m, x), control=control, checkpoint_saved=on_checkpoint)))
        if policy.is_active and not result.get("stopped_early"):
            await asyncio.to_thread(_prune, out_dir, series, policy, False)
        await enforce_project_quota(str(job.metadata.get("project_id") or "default"))
        m = result["metrics"]
        result.update({"success": True, "dataset_path": dataset,
                       "summary": f"vision-language model {model_name}, {result['parameters']['trainable']:,} of "
                                  f"{result['parameters']['total']:,} params trained, train loss {m['train_loss']}"
                                  + (f", validation perplexity {m['eval_perplexity']}" if "eval_perplexity" in m else "")
                                  + _run_note(result)})
        c.output_model_path = result["model_path"]
        job.metrics = m
        job.result = result
        await self._mark_completed(job, result)
        return result

    async def _train_components(self, job: TrainingJob, dataset: str) -> dict[str, Any]:
        """Train what the step's components assemble (ml/training/assembled.py)."""
        c = job.config
        ensure_plugins_loaded()  # on a pipeline worker: the components come from plugins
        assembly = assembly_of(c)
        out_dir = (Path(c.output_model_path) if c.output_model_path
                   else project_output_path(settings.MODEL_STORAGE_PATH, "training", job_project(job), str(job.job_id))).resolve()
        c.output_model_path = str(out_dir)
        params = ProgramParams(
            program="assembled", dataset_path=dataset, output_dir=str(out_dir),
            learning_rate=c.learning_rate, weight_decay=c.weight_decay, batch_size=c.batch_size,
            num_epochs=c.num_epochs, max_steps=c.max_steps, optimizer=c.optimizer, scheduler=c.scheduler,
            grad_clip=c.grad_clip, seed=c.seed, data_seed=c.data_seed, device="cpu" if c.device == "cpu" else "auto",
            mixed_precision=c.mixed_precision, gradient_accumulation_steps=c.gradient_accumulation_steps,
            validation_split=c.validation_split, resume_from=c.resume_from, extras=_extras(c),
            distributed=_distribution(c), early_stopping_patience=c.early_stopping_patience,
            target_metric=c.target_metric, target_op=c.target_op, target_value=c.target_value,
        )
        control = self._control_for(job)
        result: dict[str, Any] = await self._run_with_progress(
            job, lambda report: train_assembled(
                assembly, params, RunHooks(report=lambda p, m, x: report(p, m, x), control=control)))
        await enforce_project_quota(str(job.metadata.get("project_id") or "default"))
        m = result["metrics"]
        result.update({
            "success": True, "dataset_path": dataset,
            "summary": f"{assembly.model.name} from components, {result['parameters']['total']:,} params, "
                       + ", ".join(f"{k} {v}" for k, v in m.items() if k in ("train_loss", "val_loss", "val_accuracy"))
                       + _run_note(result),
        })
        c.output_model_path = result["model_path"]
        job.metrics = m
        job.result = result
        await self._mark_completed(job, result)
        return result

    async def _train_program(self, job: TrainingJob, c: Any, package: dict[str, Any], dataset: str, out_dir: Path,
                             control: Any, library: list[Component]) -> dict[str, Any]:
        """A registered training program of the graph (gan, vae, diffusion; ml/training/programs.py)."""
        spec = get_program(c.graph_task)
        distribution = _distribution(c)
        if distribution.is_distributed and library:
            raise ValueError("Distributed training cannot use custom components: the worker processes do not load them")
        params = ProgramParams(
            program=c.graph_task, package=package, dataset_path=dataset, output_dir=str(out_dir),
            learning_rate=c.learning_rate, weight_decay=c.weight_decay if c.graph_task != "gan" else 0.0,
            batch_size=c.batch_size, num_epochs=c.num_epochs, max_steps=c.max_steps, optimizer=c.optimizer,
            scheduler=c.scheduler, grad_clip=c.grad_clip, seed=c.seed, data_seed=c.data_seed, device="cpu" if c.device == "cpu" else "auto",
            mixed_precision=c.mixed_precision, gradient_accumulation_steps=c.gradient_accumulation_steps,
            validation_split=c.validation_split, resume_from=c.resume_from, options=_program_options(c),
            extras=_extras(c), distributed=distribution,
        )

        def train(report: Any) -> dict[str, Any]:
            with scoped_components(library):
                return run_program(params, RunHooks(report=lambda p, m, x: report(p, m, x), control=control))

        result: dict[str, Any] = await self._run_with_progress(job, train)
        m = result["metrics"]
        if c.graph_task == "gan":
            params_n = result["parameters"]
            detail = (f"generator, {params_n['generator']:,} params (discriminator {params_n['discriminator']:,}), "
                      f"D loss {m['d_loss']}, G loss {m['g_loss']}")
        else:
            detail = f"{result['parameters']['total']:,} params, " + ", ".join(
                f"{k} {v}" for k, v in m.items() if k in ("train_loss", "val_loss", "final_loss"))
        result.update({
            "success": True, "dataset_path": dataset, "model_graph": c.model_graph,
            "summary": f"{spec.label} {detail}" + (" (stopped)" if result.get("stopped_early") else ""),
        })
        c.output_model_path = result["model_path"]
        job.metrics = m
        job.result = result
        await self._mark_completed(job, result)
        return result

    async def _train_graph(self, job: TrainingJob, dataset: str) -> dict[str, Any]:
        """Train a saved Model Studio graph (supervised tabular / image-folder training)."""
        c = job.config
        ensure_plugins_loaded()  # on a pipeline worker: the graph may use a plugin's components
        if c.graph_artifact:
            c.model_graph, c.graph_revision = parse_graph_ref(c.graph_artifact)
        if not c.model_graph:
            raise ValueError("Choose a Model Studio graph to train (model_graph), or connect a Model Graph step")
        store = ModelGraphStore(Path(settings.MODEL_STORAGE_PATH) / "graphs")
        if c.graph_revision:
            package = store.revision(c.model_graph, c.graph_revision)
        else:
            # The saved working copy is always the latest revision; record its hash so the run names what it trained
            # (GET /model-graphs/{id}/runs).
            saved = store.get(c.model_graph)
            package, c.graph_revision = saved["package"], saved["revision"]
        out_dir = (Path(c.output_model_path) if c.output_model_path
                   else project_output_path(settings.MODEL_STORAGE_PATH, "training", job_project(job), str(job.job_id))).resolve()
        # On the step, so a stopped run's checkpoints are found without its outputs (ISS-0220).
        c.output_model_path = str(out_dir)
        policy = await _retention_policy(job)
        series: list[dict[str, Any]] = job.metadata.setdefault(METRIC_SERIES_KEY, [])
        params = GraphTrainingParams(
            package=package, dataset_path=dataset, output_dir=str(out_dir), task=c.graph_task,
            target_column=c.target_column, optimizer=c.optimizer, learning_rate=c.learning_rate,
            weight_decay=c.weight_decay, batch_size=c.batch_size, num_epochs=c.num_epochs, max_steps=c.max_steps,
            scheduler=c.scheduler, grad_clip=c.grad_clip, early_stopping_patience=c.early_stopping_patience,
            target_metric=c.target_metric, target_op=c.target_op, target_value=c.target_value,
            validation_split=c.validation_split, seed=c.seed, data_seed=c.data_seed, device="cpu" if c.device == "cpu" else "auto",
            resume_from=c.resume_from, normalization_path=c.normalization_path, cv_folds=c.cv_folds,
            mixed_precision=c.mixed_precision, gradient_accumulation_steps=c.gradient_accumulation_steps,
            extras=_extras(c), distributed=_distribution(c),
            checkpoint_every_epochs=c.checkpoint_every_epochs, keep_checkpoint=policy.keep_last,
            keep_epoch_checkpoints=policy.keep_best > 0, tokenizer_path=c.tokenizer_path,
            distill=DistillSettings(
                kind=c.distillation, teacher_path=c.teacher_model, alpha=c.distill_alpha,
                temperature=c.distill_temperature, features=c.distill_features, decay=c.distill_decay,
            ),
        )
        control = self._control_for(job)
        library = await asyncio.to_thread(custom_library, package, store.project(c.model_graph))
        if c.graph_task not in ("auto", "classification", "regression"):
            if params.distill.on:
                raise ValueError(f"Distillation works for classification and regression graphs, not for {c.graph_task}")
            return await self._train_program(job, c, package, dataset, out_dir, control, library)
        if params.distributed.is_distributed and library:
            raise ValueError("Distributed training cannot use custom components: the worker processes do not load them")

        def on_checkpoint() -> None:  # best-k: rank the epoch copies so far (the newest stays while training)
            _prune(out_dir, series, policy, keep_newest=True)

        def train(report: Any) -> dict[str, Any]:
            with scoped_components(library):
                return train_graph(params, RunHooks(report=lambda p, m, x: report(p, m, x), control=control,
                                                    checkpoint_saved=on_checkpoint))

        result: dict[str, Any] = await self._run_with_progress(job, train)
        if params.keep_epoch_checkpoints and not result.get("stopped_early"):
            await asyncio.to_thread(_prune, out_dir, series, policy, False)
        await enforce_project_quota(str(job.metadata.get("project_id") or "default"))
        m = result["metrics"]
        headline = ", ".join(f"{k} {v}" for k, v in m.items() if k in ("val_accuracy", "val_r2", "val_loss"))
        result.update({
            "success": True, "dataset_path": dataset, "model_graph": c.model_graph,
            "summary": f"{result['task']} graph model, {result['parameters']['total']:,} params, "
                       f"best epoch {result['best_epoch']}" + (f", {headline}" if headline else "")
                       + _run_note(result),
        })
        c.output_model_path = result["model_path"]
        job.metrics = m
        job.result = result
        await self._mark_completed(job, result)
        return result


def custom_library(package: dict[str, Any], project_id: str) -> list[Component]:
    """The graph components of the project's custom components, when the graph uses any (ISS-0123).

    Training runs the graph's code in this process, so a graph with custom code is refused unless the execution
    policy allows custom code in process (``custom_lowering.check_graph_execution``)."""
    if not custom_ops(ModelPackage.model_validate(package)):
        return []
    from backend.core.tenancy.identity.auth import auth_enabled

    check_graph_execution(settings.CUSTOM_CODE_EXECUTION, settings.CUSTOM_CODE_ISOLATION, auth_enabled(),
                          in_process=True)
    store = CustomComponentStore(Path(settings.MODEL_STORAGE_PATH) / "components")
    return lower_registered(store.list(project_id))


def _prune(out_dir: Path, series: list[dict[str, Any]], policy: RetentionPolicy, keep_newest: bool) -> None:
    """Apply the retention policy to the step's checkpoints (called from the training thread and at the end)."""
    try:
        apply_retention(out_dir, series, policy, keep_newest)
    except OSError:
        logger.exception("Checkpoint retention failed in %s", out_dir)


def _run_note(result: dict[str, Any]) -> str:
    """How the run ended and what it started from, for the step summary."""
    notes = []
    if result.get("resumed_from"):
        notes.append("resumed")
    if result.get("stopped_early"):
        notes.append("stopped, checkpoint kept" if result.get("checkpoint") else "stopped early")
    elif result.get("target_met"):
        notes.append("target met")
    elif result.get("early_stopped"):
        notes.append("early stopping")
    elif result.get("stop_reason") == "budget_exhausted":
        notes.append("target not met")
    if result.get("precision_note"):
        notes.append(str(result["precision_note"]))
    return f" ({'; '.join(notes)})" if notes else ""
