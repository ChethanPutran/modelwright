"""Training programs: the plugin API of the training stage, and the generic loop that runs them.

A *program* says what one training step is (VAE, diffusion, ...). The loop owns everything else: optimizer and parameter
groups, schedule, mixed precision, gradient accumulation, clipping, EMA, pause/stop through ``RunHooks``, checkpoint and
resume, early stopping, a target metric, best weights, DDP/FSDP, and the run record. A program implements ``TrainingProgram``:

- ``setup(ctx)``: build the module (one ``nn.Module`` holding everything trainable) and the datasets;
- ``step(model, batch, ctx)``: forward the batch through ``model(...)`` (so DDP sees it) and return ``(loss, metrics)``;
- ``evaluate(model, val_set, ctx)``: validation metrics (the loop applies the EMA weights around the call);
- ``state_dict()`` / ``load_state_dict()``: extra state to checkpoint (RNG streams, schedules);
- ``data_source(setup, ctx)`` and ``learning_scheme(ctx)`` (both optional, ``loop_parts.py``): other batches than the train set's,
  or another way to learn from one;
- ``conduct()`` (optional, ``conduct.py``): what is reported, checkpointed and recorded, when not the loop's own;
- ``save(out_dir, model, weights, ctx)``: rank 0 writes the deliverable from the full ``weights`` and returns result
  fields (``model`` may only be run when ``ctx.dist`` is None or not FSDP: a sharded forward is collective).

Register one with ``PROGRAMS.register(name, ProgramSpec(...))``; ``entry`` is ``"package.module:attr"``, imported when a
run starts. ``kind="loop"`` entries are program classes run by the loop; ``kind="runner"`` entries are functions
``(ProgramParams, RunHooks) -> dict`` for programs that own their loop (the supervised and GAN trainers).
"""

from __future__ import annotations

import contextlib
import importlib
import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import torch
from torch import nn

from backend.core.engines.ml.modalities.data import split_seed
from backend.core.engines.ml.registry import Registry
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.runtime.pictures import PreviewClock
from backend.core.engines.ml.runtime.pictures import save_preview as write_preview
from backend.core.engines.ml.training import distributed, parallel
from backend.core.engines.ml.training.conduct import Conduct, HasConduct, RunEnd
from backend.core.engines.ml.training.loop_parts import (
    DatasetSource,
    HasScheme,
    HasSource,
    Losses,
    Progress,
    Scheme,
)
from backend.core.engines.ml.training.optim import Amp, build_optimizer, determinism, make_ema
from backend.core.engines.ml.training.options import DistributedConfig, OptimExtras
from backend.core.engines.ml.training.targets import TargetOp, stop_reason
from backend.core.platform.first_party import install_hint, provider

logger = logging.getLogger(__name__)

CHECKPOINT_FILE = "checkpoint.pt"
PAUSE_POLL_SECONDS = 0.5
EVAL_BATCH = 256
SCHEDULERS = ("cosine", "linear", "constant")
FINITE_EVERY = 50  # batches between looks at whether the loss is still a number (a look makes the GPU wait)


class ProgramError(ValueError):
    """The program cannot run with this graph, data or configuration."""


@dataclass
class ProgramParams:
    """Everything a program run takes; ``options`` holds the program's own settings (beta, timesteps, ...)."""

    program: str
    dataset_path: str
    output_dir: str
    package: dict[str, Any] = field(default_factory=dict)
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 64
    num_epochs: int = 10
    max_steps: int = 0
    optimizer: str = "adamw"
    scheduler: str = "constant"
    grad_clip: float = 1.0
    seed: int = 42  # initialisation, shuffling, noise and dropout
    data_seed: int | None = None  # the validation split (None = seed)
    device: str = "auto"
    mixed_precision: str = "no"
    gradient_accumulation_steps: int = 1
    validation_split: float = 0.1
    resume_from: str = ""
    options: dict[str, Any] = field(default_factory=dict)
    extras: OptimExtras = field(default_factory=OptimExtras)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    early_stopping_patience: int = 0  # epochs without a lower validation (or training) loss; 0 = off
    target_metric: str = ""  # a key of an epoch's record, e.g. val_loss; empty = no target
    target_op: TargetOp = "<="
    target_value: float = 0.0
    keep_best: bool = False  # the deliverable is the best epoch's weights, not the last's


@dataclass
class ProgramContext:
    params: ProgramParams
    device: torch.device
    hooks: RunHooks
    dist: distributed.DistContext | None


@dataclass
class ProgramSetup:
    model: nn.Module
    train_set: Any  # a torch Dataset
    val_set: Any | None = None


class TrainingProgram(Protocol):
    def setup(self, ctx: ProgramContext) -> ProgramSetup: ...

    def step(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> tuple[torch.Tensor, dict[str, float]]: ...

    def evaluate(self, model: nn.Module, val_set: Any, ctx: ProgramContext) -> dict[str, float]: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...

    def save(
        self, out_dir: Path, model: nn.Module, weights: dict[str, torch.Tensor], ctx: ProgramContext
    ) -> dict[str, Any]: ...


@runtime_checkable
class MakesPictures(Protocol):
    """A program whose model generates samples the loop saves as pictures while it trains (runtime/pictures.py)."""

    def preview(self, model: nn.Module, ctx: ProgramContext) -> torch.Tensor | None: ...


@dataclass(frozen=True)
class ProgramSpec:
    name: str
    label: str
    summary: str
    entry: str  # "package.module:attr"
    kind: Literal["loop", "runner"] = "loop"
    available: bool = True  # False = listed as "coming soon"; running it fails clearly


PROGRAMS: Registry[ProgramSpec] = Registry("training program")
PROGRAMS.register(
    "supervised",
    ProgramSpec(
        "supervised",
        "Supervised (classification, regression)",
        "Cross-entropy or MSE on labelled data",
        "backend.core.engines.model_studio.programs:run_supervised",
        kind="runner",
    ),
)

PROGRAMS.register(
    "language_modeling",
    ProgramSpec(
        "language_modeling",
        "Language modeling",
        "Next-token cross-entropy on windows of a text corpus (GPT-style)",
        "backend.core.engines.model_studio.language:LanguageModelingProgram",
    ),
)
PROGRAMS.register(
    "masked_language_modeling",
    ProgramSpec(
        "masked_language_modeling",
        "Masked language modeling",
        "BERT-style: predict 15 % masked tokens (80/10/10 rule)",
        "backend.core.engines.model_studio.language:MaskedLanguageModelingProgram",
    ),
)
PROGRAMS.register(
    "records",
    ProgramSpec(
        "records",
        "Records with several inputs",
        "Classification or regression on JSONL/CSV records; each graph input reads a field (numbers, text, images or the links of a network)",
        "backend.core.engines.model_studio.records_program:RecordsProgram",
    ),
)
PROGRAMS.register(
    "seq2seq",
    ProgramSpec(
        "seq2seq",
        "Sequence to sequence",
        "Encoder-decoder from a text or a picture (or both) to a text: teacher forcing, BLEU and exact match",
        "backend.core.engines.model_studio.seq2seq_program:Seq2SeqProgram",
    ),
)
PROGRAMS.register(
    "ctc",
    ProgramSpec(
        "ctc",
        "Speech to text without a decoder (CTC)",
        "Guesses a token or a blank for every moment of a recording; word and character error rate",
        "backend.core.engines.model_studio.seq2seq_program:CtcProgram",
    ),
)


# Programs of the modelwright-generative plugin that the training step has settings for.
MULTIMODAL_PROGRAMS = ("multimodal_autoregressive", "multimodal_masked")  # tokens of a text and of one or two tokenizers
TOKEN_PROGRAMS = ("token_autoregressive", "token_masked", *MULTIMODAL_PROGRAMS)  # those that need a tokenizer
LATENT_PROGRAMS = ("diffusion", "flow_matching", *TOKEN_PROGRAMS)  # those that can work on an autoencoder's codes


def get_program(name: str) -> ProgramSpec:
    """The program; ProgramError naming the first-party plugin that brings it when it is not here."""
    plugin = provider("training_program", name) if name not in PROGRAMS else None
    if plugin is not None:
        raise ProgramError(f"To train {plugin.provides['training_program'][name]!r}, {install_hint(plugin)}")
    return PROGRAMS.get(name)


def parse_options(spec: str) -> dict[str, Any]:
    """``'beta=0.5,timesteps=200'`` -> ``{'beta': 0.5, 'timesteps': 200}`` (numbers where they parse)."""
    options: dict[str, Any] = {}
    for part in (p.strip() for p in spec.split(",")):
        if not part:
            continue
        key, sep, value = part.partition("=")
        if not sep or not key.strip():
            raise ProgramError(f"Bad program option {part!r}; write key=value")
        parsed: Any = value.strip()
        for cast in (int, float):
            try:
                parsed = cast(parsed)
                break
            except ValueError:
                continue
        options[key.strip()] = parsed
    return options


def _load_entry(entry: str) -> Any:
    module, _, attr = entry.partition(":")
    return getattr(importlib.import_module(module), attr)


def run_program(params: ProgramParams, hooks: RunHooks | None = None) -> dict[str, Any]:
    """Run the named program (spawning ranks when ``params.distributed`` asks for it); returns the run record."""
    hooks = hooks or RunHooks()
    spec = get_program(params.program)
    if not spec.available:
        raise ProgramError(f"The {spec.label} program is not built yet")
    if spec.kind == "runner":
        if params.distributed.is_distributed:
            raise ProgramError(f"The {spec.label} program does not train across processes yet; use the loop programs")
        return dict(_load_entry(spec.entry)(params, hooks))
    return parallel.start(_run_loop_program, params, params.distributed, hooks)


def _run_loop_program(params: ProgramParams, hooks: RunHooks) -> dict[str, Any]:
    """Module-level so spawned ranks can import it."""
    spec = PROGRAMS.get(params.program)
    return train_with_loop(_load_entry(spec.entry)(), params, hooks)


def _scheduler(name: str, optimizer: torch.optim.Optimizer, total_steps: int) -> Any:
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps))
    if name == "linear":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: max(0.0, 1.0 - s / max(1, total_steps)))
    if name == "constant":
        return None
    raise ProgramError(f"Unknown scheduler {name!r}; use cosine, linear or constant")


def train_with_loop(program: TrainingProgram, params: ProgramParams, hooks: RunHooks) -> dict[str, Any]:
    """The generic loop (see the module docstring); one call is one rank."""
    with determinism(params.extras.deterministic) as determinism_state:
        return _loop(program, params, hooks, determinism_state)


def _loop(
    program: TrainingProgram, params: ProgramParams, hooks: RunHooks, determinism_state: dict[str, Any]
) -> dict[str, Any]:
    started = time.time()
    torch.manual_seed(params.seed)
    par = parallel.Parallel(params.distributed)
    is_main = par.is_main
    accumulation = params.gradient_accumulation_steps
    conduct = program.conduct() if isinstance(program, HasConduct) else Conduct()
    error = conduct.error or ProgramError
    if par.fsdp and params.extras.ema_decay > 0:
        raise error("ema_decay is not supported with FSDP; use DDP or turn the average off")
    if refusal := par.refusal(params.mixed_precision):
        raise error(refusal)
    device = par.device(params.device)
    ctx = ProgramContext(params, device, hooks, par.ctx)
    hooks.report(2, f"Preparing the {params.program} program", {})
    setup = program.setup(ctx)
    model = setup.model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    amp = Amp(params.mixed_precision, device)
    ema = make_ema(model, params.extras.ema_decay)
    source = (
        program.data_source(setup, ctx)
        if isinstance(program, HasSource)
        else DatasetSource(setup.train_set, params.batch_size, params.seed, par.sampler(setup.train_set, params.seed))
    )
    scheme = program.learning_scheme(ctx) if isinstance(program, HasScheme) else Scheme()
    progress = Progress(
        params.early_stopping_patience, params.target_metric, params.target_op, params.target_value, params.keep_best,
        conduct.monitors,
    )
    micro_batches = par.batches(len(source), accumulation)
    steps_per_epoch = math.ceil(micro_batches / accumulation)
    total_steps = steps_per_epoch * params.num_epochs
    if params.max_steps:
        total_steps = min(total_steps, params.max_steps)
    trained = scheme.prepare(model, ctx)
    forward_model = par.wrap(model)
    try:
        optimizer = build_optimizer(
            params.optimizer,
            trained,
            params.learning_rate,
            params.weight_decay,
            params.extras.no_decay_bias_norm,
            params.extras.lr_multipliers,
        )
        if params.scheduler not in SCHEDULERS:
            raise ValueError(f"Unknown scheduler {params.scheduler!r}; use cosine, linear or constant")
    except ValueError as exc:
        raise error(str(exc)) from exc
    scheduler = _scheduler(params.scheduler, optimizer, total_steps)
    forward_model = par.attach(
        model, forward_model, optimizer, scheduler, params.batch_size, accumulation, params.grad_clip
    )

    out_dir = Path(params.output_dir)
    checkpoint_path = out_dir / CHECKPOINT_FILE
    history: list[dict[str, Any]] = []
    step, start_epoch, stopped, paused_seconds = 0, 1, False, 0.0
    saved_epoch = -1
    steps_between_reports = max(1, steps_per_epoch // conduct.report_every_steps) if conduct.report_every_steps else 0

    def save_checkpoint(epoch_done: int, records: list[dict[str, Any]]) -> None:
        nonlocal saved_epoch
        saved_epoch = epoch_done
        weights = par.weights(model)  # collective under FSDP
        if not is_main:
            return
        out_dir.mkdir(parents=True, exist_ok=True)
        state = {
            "epoch": epoch_done,
            "step": step,
            "model": weights,
            "optimizer": par.optimizer_state(optimizer),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "ema": ema.state_dict() if ema else None,
            "history": json.dumps(records),
            **(progress.state_dict() if progress.watching else {}),
            **({"source_state": at} if (at := source.state_dict()) else {}),
        }
        torch.save(conduct.checkpoint(state, params, program, scheme), checkpoint_path)
        conduct.saved(checkpoint_path, step, hooks)

    resumed_from = ""
    if params.resume_from:
        ckpt_file = Path(params.resume_from)
        ckpt_file = ckpt_file / CHECKPOINT_FILE if ckpt_file.is_dir() else ckpt_file
        if not ckpt_file.is_file():
            raise error(f"No checkpoint to resume from at {ckpt_file}")
        ckpt = torch.load(ckpt_file, map_location=device, weights_only=True)
        if why := conduct.check(ckpt, params):
            raise error(why)
        par.load_weights(model, ckpt["model"])
        if ckpt.get("optimizer"):
            optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler and ckpt.get("scheduler"):
            scheduler.load_state_dict(ckpt["scheduler"])
        if ema and ckpt.get("ema"):
            ema.load_state_dict(ckpt["ema"])
        conduct.restore(ckpt, program, scheme)
        progress.load_state_dict(ckpt)
        source.load_state_dict(ckpt.get("source_state") or {})
        step, start_epoch = int(ckpt["step"]), int(ckpt["epoch"]) + 1
        history = json.loads(ckpt["history"])
        resumed_from = str(ckpt_file)
        hooks.report(5, f"Resumed from epoch {start_epoch - 1}, step {step}", {})

    def check_control() -> bool:
        nonlocal paused_seconds
        signal = hooks.control()
        if signal == "paused":
            hooks.report(None, "Training paused", {})
            t0 = time.time()
            while signal == "paused":
                time.sleep(PAUSE_POLL_SECONDS)
                signal = hooks.control()
            paused_seconds += time.time() - t0
        return signal == "stopped"

    def evaluate() -> dict[str, float]:
        if setup.val_set is None:
            return {}
        model.eval()
        try:
            with torch.no_grad(), ema.applied(model) if ema else contextlib.nullcontext(), amp.autocast():
                return program.evaluate(model, setup.val_set, ctx)
        finally:
            model.train()

    def save_preview() -> None:
        """Pictures of the model as it is now (its average, with EMA), when the program makes any."""
        if not is_main or not isinstance(program, MakesPictures):
            return
        model.eval()
        try:
            with torch.no_grad(), ema.applied(model) if ema else contextlib.nullcontext():
                samples = program.preview(model, ctx)
        finally:
            model.train()
        if samples is not None:
            write_preview(samples, out_dir, step, sound=bool(getattr(program, "makes_sound", False)))

    previews = PreviewClock(total_steps, start=step)
    model.train()
    place = f"{device.type}{f', {par.world_size} processes' if par.ctx else ''}"
    hooks.report(5, conduct.start_message(n_params, params, place), {})
    for epoch in range(start_epoch, params.num_epochs + 1):
        if step >= total_steps:
            break
        source.set_epoch(epoch)
        totals: dict[str, float] = {}
        losses, batches = Losses(), 0
        optimizer.zero_grad()
        for micro, batch in enumerate(source.batches(model)):
            if micro == micro_batches:
                break
            if check_control():
                stopped = True
                break
            window = min(accumulation, micro_batches - (micro // accumulation) * accumulation)
            boundary = (micro + 1) % accumulation == 0 or micro == micro_batches - 1
            with par.accumulating(forward_model, boundary):
                with amp.autocast():
                    loss, metrics = scheme.loss(program, forward_model, batch, ctx)
                par.backward(amp, loss, window)
            losses.add(loss, conduct.weight(batch))
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + value
            if len(losses) % FINITE_EVERY == 0 and not losses.finite():
                raise error(_diverged(step))
            if not boundary:
                continue
            par.step(amp, optimizer, scheduler, model.parameters(), params.grad_clip)
            if ema:
                ema.update(model)
            scheme.after_step(model)
            step += 1
            batches += 1
            if steps_between_reports and step % steps_between_reports == 0:
                hooks.report(
                    5 + 90 * step / total_steps,
                    f"Epoch {epoch} step {step}/{total_steps}",
                    {"train_loss": round(losses.mean(), 5), "step": step},
                )
            if step >= total_steps:
                break
        if not losses.finite():  # before anything of this epoch is saved
            raise error(_diverged(step))
        seen = max(len(losses), 1)
        means = {"loss": losses.mean(), **{k: v / seen for k, v in totals.items()}}
        record = conduct.record(epoch, step, means if len(losses) or conduct.records_stopped_epoch else {})
        record.update({f"val_{k}": v for k, v in evaluate().items()})
        # An interrupted epoch counts as not done: a resume repeats it.
        partial = stopped and batches < steps_per_epoch
        if stopped and not conduct.records_stopped_epoch:
            save_checkpoint(epoch - 1 if partial else epoch, history)
            break
        history.append(record)
        if progress.observe(record) and progress.keep_best:
            with ema.applied(model) if ema else contextlib.nullcontext():
                progress.best_state = par.weights(model)
        message, reported = conduct.epoch_report(record, step)
        hooks.report(5 + 90 * step / max(total_steps, 1), message, reported)
        if stopped:
            save_checkpoint(epoch - 1 if partial else epoch, history[:-1] if partial else history)
            break
        if conduct.checkpoint_due(epoch):
            save_checkpoint(epoch, history)
        if previews.due(step):
            save_preview()
        if step >= total_steps:
            break
        if why := progress.stop_message(record):
            hooks.report(5 + 90 * step / max(total_steps, 1), why, {})
            break

    if conduct.keep_checkpoint and not stopped and history and saved_epoch != history[-1]["epoch"]:
        save_checkpoint(history[-1]["epoch"], history)  # also when the interval skipped the last epoch
    if progress.best_state is not None:  # already the averaged weights, when an average is on
        par.load_weights(model, progress.best_state)
    elif ema:  # the deliverable carries the averaged weights
        with ema.applied(model):
            averaged = par.weights(model)
        par.load_weights(model, averaged)
    final = evaluate_after_ema(program, model, setup, ctx, amp)
    full = par.weights(model)
    save_preview()
    if not is_main:
        return {"rank": par.rank}
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = program.save(out_dir, model, full, ctx)
    if not stopped and not conduct.keep_checkpoint:
        checkpoint_path.unlink(missing_ok=True)
    last = history[-1] if history else {}
    result: dict[str, Any] = {
        "model_path": str(out_dir),
        "task": params.program,
        "program": params.program,
        "parameters": {"total": n_params},
        "metrics": {
            **{k: round(v, 6) for k, v in last.items() if isinstance(v, float)},
            **{f"final_{k}": round(v, 6) for k, v in final.items()},
        },
        "history": history,
        "epochs": len(history),
        "steps": step,
        "stopped_early": stopped,
        "resumed_from": resumed_from,
        "checkpoint": str(checkpoint_path) if stopped else "",
        "seconds": round(time.time() - started - paused_seconds, 2),
        "device": device.type,
        "optimizer": params.optimizer,
        "seed": params.seed,
        "data_seed": split_seed(params.data_seed, params.seed),
        "precision": amp.mode,
        "gradient_accumulation_steps": accumulation,
        "ema_decay": params.extras.ema_decay,
        "determinism": determinism_state,
        "distributed": par.summary(),
        **({"precision_note": amp.note} if amp.note else {}),
        **(_stopping_record(progress, params, stopped) if progress.watching else {}),
    }
    result = conduct.result(RunEnd(result, extra, history, final, out_dir, checkpoint_path))
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=str))
    hooks.report(100, conduct.done_message(params, stopped), result["metrics"])
    return result


def _diverged(step: int) -> str:
    return f"The loss stopped being a finite number by step {step}; lower the learning rate"


def _stopping_record(progress: Progress, params: ProgramParams, stopped: bool) -> dict[str, Any]:
    return {
        "best_epoch": progress.best_epoch,
        "early_stopped": progress.early_stopped,
        "target_met": progress.target_hit,
        "stop_reason": stop_reason(
            stopped=stopped,
            target_hit=progress.target_hit,
            early_stopped=progress.early_stopped,
            has_target=bool(params.target_metric),
        ),
    }


def evaluate_after_ema(
    program: TrainingProgram, model: nn.Module, setup: ProgramSetup, ctx: ProgramContext, amp: Amp
) -> dict[str, float]:
    """Validation metrics of the final weights (the EMA weights are already loaded when an average is on)."""
    if setup.val_set is None:
        return {}
    model.eval()
    try:
        with torch.no_grad(), amp.autocast():
            return program.evaluate(model, setup.val_set, ctx)
    finally:
        model.train()
