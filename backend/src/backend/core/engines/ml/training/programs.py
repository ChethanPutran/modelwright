"""Training programs: the plugin API of the training stage, and the generic loop that runs them.

A *program* says what one training step is (VAE, diffusion, ...). The loop owns everything else: optimizer and parameter
groups, schedule, mixed precision, gradient accumulation, clipping, EMA, pause/stop through ``RunHooks``, checkpoint and
resume, DDP/FSDP, and the run record. A program implements ``TrainingProgram``:

- ``setup(ctx)``: build the module (one ``nn.Module`` holding everything trainable) and the datasets;
- ``step(model, batch, ctx)``: forward the batch through ``model(...)`` (so DDP sees it) and return ``(loss, metrics)``;
- ``evaluate(model, val_set, ctx)``: validation metrics (the loop applies the EMA weights around the call);
- ``state_dict()`` / ``load_state_dict()``: extra state to checkpoint (RNG streams, schedules);
- ``save(out_dir, model, weights, ctx)``: rank 0 writes the deliverable from the full ``weights`` and returns result
  fields (``model`` may only be run when ``ctx.dist`` is None or not FSDP: a sharded forward is collective).

Register one with ``PROGRAMS.register(name, ProgramSpec(...))``; ``entry`` is ``"package.module:attr"``, imported when a
run starts. ``kind="loop"`` entries are program classes run by the loop; ``kind="runner"`` entries are functions
``(ProgramParams, RunHooks) -> dict`` for programs that own their loop (the built-in supervised and GAN trainers).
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
from backend.core.engines.ml.training import distributed
from backend.core.engines.ml.training.optim import Amp, build_optimizer, determinism, make_ema
from backend.core.engines.ml.training.options import DistributedConfig, OptimExtras

logger = logging.getLogger(__name__)

CHECKPOINT_FILE = "checkpoint.pt"
PAUSE_POLL_SECONDS = 0.5
EVAL_BATCH = 256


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
    "gan",
    ProgramSpec(
        "gan",
        "GAN",
        "Generator against a discriminator submodel",
        "backend.core.engines.model_studio.programs:run_gan",
        kind="runner",
    ),
)
PROGRAMS.register(
    "vae",
    ProgramSpec(
        "vae",
        "VAE",
        "Reconstruction plus a KL term on the latent",
        "backend.core.engines.model_studio.generative:VaeProgram",
    ),
)
PROGRAMS.register(
    "diffusion",
    ProgramSpec(
        "diffusion",
        "Diffusion (DDPM)",
        "Noise prediction with a DDPM schedule and ancestral sampler",
        "backend.core.engines.model_studio.generative:DiffusionProgram",
    ),
)
PROGRAMS.register(
    "flow_matching",
    ProgramSpec(
        "flow_matching",
        "Flow matching",
        "Velocity regression along straight paths from noise, Euler sampler",
        "backend.core.engines.model_studio.generative:FlowMatchingProgram",
    ),
)
PROGRAMS.register(
    "tokenizer",
    ProgramSpec(
        "tokenizer",
        "Tokenizer for pictures and clips",
        "Rebuilds its input through a quantizer, whose codes are tokens",
        "backend.core.engines.model_studio.token_programs:TokenizerProgram",
    ),
)
PROGRAMS.register(
    "token_autoregressive",
    ProgramSpec(
        "token_autoregressive",
        "Token generation, one by one",
        "A causal model writes the tokens of a trained tokenizer",
        "backend.core.engines.model_studio.token_programs:TokenAutoregressiveProgram",
    ),
)
PROGRAMS.register(
    "token_masked",
    ProgramSpec(
        "token_masked",
        "Token generation by filling in",
        "Predicts hidden tokens of a trained tokenizer, many at a time (MaskGIT)",
        "backend.core.engines.model_studio.token_programs:TokenMaskedProgram",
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


PROGRAMS.register(
    "multimodal_autoregressive",
    ProgramSpec(
        "multimodal_autoregressive",
        "Multimodal tokens, one by one",
        "A causal model writes a text and the tokens of pictures, clips or sounds in one sequence, in any order",
        "backend.core.engines.model_studio.multimodal_programs:MultimodalAutoregressiveProgram",
    ),
)
PROGRAMS.register(
    "multimodal_masked",
    ProgramSpec(
        "multimodal_masked",
        "Multimodal tokens, by filling in",
        "Fills in any hidden part of a text and of picture, clip or sound tokens, many at a time (4M)",
        "backend.core.engines.model_studio.multimodal_programs:MultimodalMaskedProgram",
    ),
)

MULTIMODAL_PROGRAMS = ("multimodal_autoregressive", "multimodal_masked")  # tokens of a text and of one or two tokenizers
TOKEN_PROGRAMS = ("token_autoregressive", "token_masked", *MULTIMODAL_PROGRAMS)  # those that need a tokenizer
LATENT_PROGRAMS = ("diffusion", "flow_matching", *TOKEN_PROGRAMS)  # those that can work on an autoencoder's codes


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
    spec = PROGRAMS.get(params.program)
    if not spec.available:
        raise ProgramError(f"The {spec.label} program is not built yet")
    if spec.kind == "runner":
        if params.distributed.is_distributed:
            raise ProgramError(f"The {spec.label} program does not train across processes yet; use the loop programs")
        return dict(_load_entry(spec.entry)(params, hooks))
    if distributed.current() is None and params.distributed.is_distributed:
        return distributed.launch(_run_loop_program, params, params.distributed, hooks)
    return _run_loop_program(params, hooks)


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
    dctx = distributed.current()
    is_main = dctx is None or dctx.is_main
    accumulation = params.gradient_accumulation_steps
    if dctx is not None and dctx.strategy == "fsdp" and params.extras.ema_decay > 0:
        raise ProgramError("ema_decay is not supported with FSDP; use DDP or turn the average off")
    device = (
        dctx.device if dctx else torch.device("cuda" if params.device != "cpu" and torch.cuda.is_available() else "cpu")
    )
    ctx = ProgramContext(params, device, hooks, dctx)
    hooks.report(2, f"Preparing the {params.program} program", {})
    setup = program.setup(ctx)
    model = setup.model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    amp = Amp(params.mixed_precision, device)
    ema = make_ema(model, params.extras.ema_decay)
    sampler = distributed.distributed_sampler(setup.train_set, dctx, params.seed) if dctx else None
    loader = torch.utils.data.DataLoader(
        setup.train_set,
        batch_size=params.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        generator=torch.Generator().manual_seed(params.seed),
    )
    micro_batches = max(1, len(loader))
    steps_per_epoch = math.ceil(micro_batches / accumulation)
    total_steps = steps_per_epoch * params.num_epochs
    if params.max_steps:
        total_steps = min(total_steps, params.max_steps)
    forward_model = distributed.wrap_model(model, dctx) if dctx else model
    try:
        optimizer = build_optimizer(
            params.optimizer,
            model,
            params.learning_rate,
            params.weight_decay,
            params.extras.no_decay_bias_norm,
            params.extras.lr_multipliers,
        )
    except ValueError as exc:
        raise ProgramError(str(exc)) from exc
    scheduler = _scheduler(params.scheduler, optimizer, total_steps)

    out_dir = Path(params.output_dir)
    checkpoint_path = out_dir / CHECKPOINT_FILE
    history: list[dict[str, Any]] = []
    step, start_epoch, stopped, paused_seconds = 0, 1, False, 0.0

    def save_checkpoint(epoch_done: int) -> None:
        weights = distributed.full_state_dict(model, dctx)  # collective under FSDP
        if not is_main:
            return
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "program": params.program,
                "epoch": epoch_done,
                "step": step,
                "model": weights,
                "optimizer": None if dctx and dctx.strategy == "fsdp" else optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler else None,
                "ema": ema.state_dict() if ema else None,
                "program_state": program.state_dict(),
                "history": json.dumps(history),
            },
            checkpoint_path,
        )
        hooks.checkpoint_saved()

    resumed_from = ""
    if params.resume_from:
        ckpt_file = Path(params.resume_from)
        ckpt_file = ckpt_file / CHECKPOINT_FILE if ckpt_file.is_dir() else ckpt_file
        if not ckpt_file.is_file():
            raise ProgramError(f"No checkpoint to resume from at {ckpt_file}")
        ckpt = torch.load(ckpt_file, map_location=device, weights_only=True)
        if ckpt.get("program") != params.program:
            raise ProgramError(f"The checkpoint is from the {ckpt.get('program')} program, not {params.program}")
        distributed.load_full_state_dict(model, ckpt["model"], dctx)
        if ckpt.get("optimizer"):
            optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler and ckpt.get("scheduler"):
            scheduler.load_state_dict(ckpt["scheduler"])
        if ema and ckpt.get("ema"):
            ema.load_state_dict(ckpt["ema"])
        program.load_state_dict(ckpt.get("program_state") or {})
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
    hooks.report(
        5, f"Training {n_params:,} parameters ({device.type}{f', {dctx.world_size} processes' if dctx else ''})", {}
    )
    for epoch in range(start_epoch, params.num_epochs + 1):
        if step >= total_steps:
            break
        if sampler is not None:
            sampler.set_epoch(epoch)
        totals: dict[str, float] = {}
        seen, batches = 0, 0
        optimizer.zero_grad()
        for micro, batch in enumerate(loader):
            if check_control():
                stopped = True
                break
            window = min(accumulation, micro_batches - (micro // accumulation) * accumulation)
            boundary = (micro + 1) % accumulation == 0 or micro == micro_batches - 1
            no_sync = getattr(forward_model, "no_sync", None)
            sync = no_sync() if no_sync is not None and not boundary else contextlib.nullcontext()
            with sync:
                with amp.autocast():
                    loss, metrics = program.step(forward_model, batch, ctx)
                if not torch.isfinite(loss):
                    raise ProgramError(f"The loss became {float(loss)} at step {step}; lower the learning rate")
                amp.backward(loss / window)
            for name, value in {"loss": float(loss), **metrics}.items():
                totals[name] = totals.get(name, 0.0) + value
            seen += 1
            if not boundary:
                continue
            if params.grad_clip > 0:
                amp.unscale(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), params.grad_clip)
            amp.step(optimizer)
            optimizer.zero_grad()
            if scheduler:
                scheduler.step()
            if ema:
                ema.update(model)
            step += 1
            batches += 1
            if step >= total_steps:
                break
        record: dict[str, Any] = {
            "epoch": epoch,
            "step": step,
            **{f"train_{k}": v / max(seen, 1) for k, v in totals.items()},
        }
        record.update({f"val_{k}": v for k, v in evaluate().items()})
        if stopped:
            # An interrupted epoch counts as not done: a resume repeats it.
            save_checkpoint(epoch if batches >= steps_per_epoch else epoch - 1)
            break
        history.append(record)
        hooks.report(
            5 + 90 * step / max(total_steps, 1),
            f"epoch {epoch}, loss {record.get('train_loss', math.nan):.4f}",
            {k: round(v, 5) if isinstance(v, float) else v for k, v in record.items()},
        )
        save_checkpoint(epoch)
        if previews.due(step):
            save_preview()
        if step >= total_steps:
            break

    if ema:  # the deliverable carries the averaged weights
        with ema.applied(model):
            averaged = distributed.full_state_dict(model, dctx)
        distributed.load_full_state_dict(model, averaged, dctx)
    final = evaluate_after_ema(program, model, setup, ctx, amp)
    full = distributed.full_state_dict(model, dctx)
    save_preview()
    if not is_main:
        return {"rank": dctx.rank if dctx else 0}
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = program.save(out_dir, model, full, ctx)
    if not stopped:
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
        "distributed": distributed.summary(params.distributed) if dctx else None,
        **({"precision_note": amp.note} if amp.note else {}),
        **extra,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=str))
    hooks.report(100, f"{params.program} training finished" + (" (stopped)" if stopped else ""), result["metrics"])
    return result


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
