"""The language-model trainer as a program of the generic loop (D29 §8, step 7).

One optimizer step is one of the loop's epochs. The source gives a step's window of micro-batches as one batch, the
scheme learns from it, and the conduct reports, checkpoints and records the run as the Hugging Face ``Trainer`` did,
which trained these models before. Shuffling is accelerate's seeded sampler and the schedules are transformers', so a
run takes the same batches, steps and random numbers as it did then.
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import shutil
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.runtime.prompt_runtime import PromptedLM, save_prompt_model
from backend.core.engines.ml.training import distributed
from backend.core.engines.ml.training.conduct import Conduct, LoopState, RunEnd
from backend.core.engines.ml.training.loop_parts import Scheme, Turn
from backend.core.engines.ml.training.optim import build_optimizer, make_ema
from backend.core.engines.ml.training.programs import (
    PAUSE_POLL_SECONDS,
    ProgramContext,
    ProgramParams,
    ProgramSetup,
    train_with_loop,
)
from backend.core.engines.ml.training.targets import TargetOp, stop_reason, target_met
from backend.core.engines.ml.training.unfreeze import Unfreezing

from . import lm_checkpoint
from . import trainer as lm
from .adapters import PROMPTS, get_strategy, load_options, with_prompt

if TYPE_CHECKING:
    from torch import nn

logger = logging.getLogger(__name__)

IGNORED_LABEL = -100
SCHEDULES = {"linear": "linear", "cosine": "cosine", "constant": "constant_with_warmup"}
# The names the optimizers of these models were grouped by: no weight decay on biases and norms.
NO_DECAY_PATTERNS = [r"bias", r"layernorm", r"rmsnorm", r"(?:^|\.)norm(?:$|\.)", r"_norm(?:$|\.)"]


def perplexity(loss: float) -> float:
    return math.exp(min(20, loss))


def train(params: lm.LMTrainingParams, hooks: RunHooks) -> dict[str, Any]:
    """One process of a run."""
    program = LanguageProgram(params, hooks)
    # The loop stops only between steps, so the controls are looked at after each one (``_Update.after_step``): the
    # loop is given what was seen there.
    seen = RunHooks(report=hooks.report, control=lambda: program.signal, checkpoint_saved=hooks.checkpoint_saved)
    return train_with_loop(program, _loop_params(params), seen)


def _loop_params(params: lm.LMTrainingParams) -> ProgramParams:
    return ProgramParams(
        program="language_modeling",
        dataset_path=params.dataset_path,
        output_dir=params.output_dir,
        learning_rate=params.learning_rate,
        weight_decay=params.weight_decay,
        batch_size=params.batch_size,
        optimizer=params.optimizer,
        scheduler=params.scheduler,
        grad_clip=params.grad_clip,
        seed=params.seed,
        device=params.device,
        mixed_precision=params.mixed_precision,
        validation_split=params.validation_split,
        resume_from=params.resume_from or "",
        # The weight average is the program's own: evaluations during training read the weights being trained.
        extras=params.extras.model_copy(update={"ema_decay": 0.0}),
        distributed=params.distributed,
        early_stopping_patience=params.early_stopping_patience,
        target_metric=params.target_metric,
        target_op=cast("TargetOp", params.target_op),
        target_value=params.target_value,
    )


def _loader(
    dataset: Any,
    batch_size: int,
    collate: Any,
    device: torch.device,
    par: distributed.DistContext | None,
    shuffle: bool,
) -> Any:
    """This process's batches of a dataset, as accelerate prepares them."""
    from accelerate.data_loader import prepare_data_loader

    sampler: Any = torch.utils.data.RandomSampler(dataset) if shuffle else torch.utils.data.SequentialSampler(dataset)
    loader: Any = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, collate_fn=collate, pin_memory=device.type == "cuda"
    )
    return prepare_data_loader(
        loader,
        device=device,
        num_processes=par.world_size if par else 1,
        process_index=par.rank if par else 0,
        put_on_device=False,
        use_seedable_sampler=True,
    )


class _Windows:
    """The loop's source: the micro-batches of one optimizer step, epoch after epoch of the data."""

    def __init__(self, loader: Any, accumulation: int, whole_windows: bool) -> None:
        self.loader, self.accumulation = loader, accumulation
        length = len(loader)
        if whole_windows:  # DeepSpeed steps after every ``accumulation`` micro-batches, so no short window
            if length < accumulation:
                raise ValueError(
                    f"DeepSpeed needs at least {accumulation} batches per process and epoch (the gradient "
                    f"accumulation); there are {length}. Lower the accumulation or the batch size."
                )
            length -= length % accumulation
        self.length = length  # micro-batches an epoch
        self.per_epoch = max(1, math.ceil(length / accumulation))  # optimizer steps an epoch
        self.step = 0  # optimizer steps taken
        self.position = self.pending = 0.0  # epochs of data taken, and after the window handed out
        self.iterator: Any = None
        self.restore: Any = None  # set by a resume: puts the random state back

    def __len__(self) -> int:
        return 1

    def set_epoch(self, epoch: int) -> None:
        return None  # the loop's epochs are steps; the data's are counted here

    def resume(self, step: int, restore: Any) -> None:
        self.step, self.restore, self.position = step, restore, step / self.per_epoch

    def batches(self, model: Any) -> Any:
        yield self._window()

    def _window(self) -> list[Any]:
        epoch, done = divmod(self.step, self.per_epoch)
        restore, self.restore = self.restore, None
        if done == 0 or self.iterator is None:
            loader = self.loader
            if done:  # resumed part of the way through an epoch
                from accelerate.data_loader import skip_first_batches

                loader = skip_first_batches(loader, done * self.accumulation)
            elif restore:
                restore()
                restore = None
            loader.set_epoch(epoch)
            self.iterator = iter(loader)
        count = min(self.accumulation, self.length - done * self.accumulation)
        window = [next(self.iterator) for _ in range(count)]
        if restore:  # only now: skipping the batches already seen drew random numbers
            restore()
        self.pending = epoch + (done * self.accumulation + count) / self.length
        return window

    def taken(self) -> None:
        """The window handed out was learnt from. (The loop asks for one before it looks at the controls, so a
        stopped run holds one it never used.)"""
        self.step, self.position = self.step + 1, self.pending

    def state_dict(self) -> dict[str, Any]:
        return {}  # the step says where the data is

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return None


class LanguageProgram:
    """A language model learning next or masked tokens, fully or through an adapter."""

    def __init__(self, params: lm.LMTrainingParams, hooks: RunHooks) -> None:
        self.params, self.hooks = params, hooks
        self.signal: str | None = None  # the controls as they were after the last step
        self.paused_seconds = 0.0
        self.ema: Any = None
        self.unfreezing: Unfreezing | None = None
        self.source: _Windows | None = None
        self.resumed: lm_checkpoint.Resumed | None = None
        self.lora: dict[str, Any] | None = None
        self.prompt: dict[str, Any] | None = None
        self.log: list[dict[str, Any]] = []  # the run record's history
        self.evaluations: list[float] = []  # every validation loss of this run, the final one too
        self.losses: list[float] = []  # each step's training loss
        self.logged_losses = 0  # how many of them a report has covered
        self.learning_rate = 0.0
        self.grad_norm: Any = None
        self.scaler: Any = None

    # -- setting up ----------------------------------------------------------------------------------------------

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        from transformers import DataCollatorForLanguageModeling, set_seed

        params, run = self.params, self.hooks
        set_seed(params.seed)
        Path(params.output_dir).mkdir(parents=True, exist_ok=True)
        if params.resume_from and lm_checkpoint.latest_checkpoint(params.resume_from) is None:
            raise ValueError(f"No checkpoint to resume from in {params.resume_from} (it keeps one only when stopped)")
        run.report(2, "Loading dataset", {})
        train_texts, val_texts = lm.corpus(params.dataset_path, params.text_field, params.validation_split)
        if not train_texts:
            raise ValueError(f"No training text in {params.dataset_path}")
        self.first_text = next(iter(train_texts))

        run.report(5, "Loading tokenizer and model", {})
        self.tok, self.tok_source = lm._load_tokenizer(params)
        model = self._model(ctx.device)
        self.counts = lm.param_count(model)
        if params.unfreeze_every:
            self.unfreezing = Unfreezing(model, params.unfreeze_every)
        if params.gradient_checkpointing:
            # Also works when the embeddings are frozen.
            cast(Any, model).gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if ctx.dist is not None and ctx.dist.strategy in ("fsdp", "deepspeed"):
            model.float()  # one type per shard group; the precision is applied by autocast

        run.report(8, f"Tokenizing {len(train_texts)} train / {len(val_texts)} validation texts", {})
        tokenize = partial(
            lm._tokenized_dataset,
            tok=self.tok,
            max_length=params.max_length,
            objective=params.objective,
            scratch=params.output_dir,
        )
        train_set, self.train_tokens = tokenize(train_texts)
        val_set = tokenize(val_texts)[0] if len(val_texts) else None
        self.collate = DataCollatorForLanguageModeling(self.tok, mlm=params.objective == "masked", mlm_probability=0.15)
        world = ctx.dist.world_size if ctx.dist else 1
        per_step = params.batch_size * params.gradient_accumulation_steps * world
        planned = math.ceil(max(1, math.ceil(len(train_set) / per_step)) * params.num_epochs)
        self.max_steps = min(planned, params.max_steps) if params.max_steps and params.max_steps > 0 else planned
        self.eval_every = max(1, self.max_steps // 5)
        self.log_every = max(1, min(10, self.max_steps // 20 or 1))
        val_loader = None
        if val_set is not None:
            val_loader = _loader(val_set, params.batch_size, self.collate, ctx.device, ctx.dist, shuffle=False)
        self.train_set = train_set
        set_seed(params.seed)  # what training draws does not depend on how the model was made
        return ProgramSetup(model, train_set, val_set=val_loader)

    def _model(self, device: torch.device) -> nn.Module:
        params = self.params
        strategy = get_strategy(params.strategy)
        options = load_options(strategy, device)
        model: Any
        model, self.model_source = lm._build_model(params, self.tok, options)
        if options is not None:
            from peft import prepare_model_for_kbit_training

            prepare: Any = prepare_model_for_kbit_training  # peft leaves it untyped
            model = prepare(model, use_gradient_checkpointing=False)
        if params.strategy in PROMPTS:
            model, self.prompt = with_prompt(model, params.strategy, params.virtual_tokens, params.max_length)
        elif strategy.low_rank:
            from peft import LoraConfig, TaskType, get_peft_model

            targets = params.lora_target_modules or lm.lora_targets(model)
            task = TaskType.CAUSAL_LM if params.objective == "causal" else TaskType.FEATURE_EXTRACTION
            config = LoraConfig(
                r=params.lora_r,
                lora_alpha=params.lora_alpha,
                lora_dropout=params.lora_dropout,
                target_modules=targets,
                task_type=task,
                fan_in_fan_out=any(t == "c_attn" for t in targets),
            )
            model = get_peft_model(model, config)
            self.lora = {"target_modules": targets, "r": params.lora_r, "alpha": params.lora_alpha}
        return cast("nn.Module", model)

    def data_source(self, setup: ProgramSetup, ctx: ProgramContext) -> _Windows:
        params = self.params
        loader = _loader(self.train_set, params.batch_size, self.collate, ctx.device, ctx.dist, shuffle=True)
        deepspeed = ctx.dist is not None and ctx.dist.strategy == "deepspeed"
        self.source = _Windows(loader, params.gradient_accumulation_steps, whole_windows=deepspeed)
        return self.source

    def learning_scheme(self, ctx: ProgramContext) -> Scheme:
        self.scheme = _Update(self, ctx)
        return self.scheme

    def conduct(self) -> Conduct:
        return _LanguageConduct(self)

    # -- during training -------------------------------------------------------------------------------------------

    def step(self, model: Any, batch: Any, ctx: ProgramContext) -> tuple[torch.Tensor, dict[str, float]]:
        return model(**{k: v.to(ctx.device) for k, v in batch.items()}, **self.scheme.no_cache).loss, {}

    def look_at_controls(self, ctx: ProgramContext) -> None:
        """Stop and pause, looked at between steps; every process follows the main one."""
        signal = _agreed(self.hooks.control(), ctx)
        if signal == "paused":
            started = time.time()
            self.hooks.report(None, "Training paused", {})
            while signal == "paused":
                time.sleep(PAUSE_POLL_SECONDS)
                signal = _agreed(self.hooks.control(), ctx)
            self.paused_seconds += time.time() - started
            if signal != "stopped":
                self.hooks.report(None, "Training resumed", {})
        self.signal = "stopped" if signal == "stopped" else None

    def evaluate(self, model: Any, val_set: Any, ctx: ProgramContext) -> dict[str, float]:
        total = torch.zeros(2, dtype=torch.float64, device=ctx.device)  # the loss times the rows, and the rows
        for batch in val_set:
            rows = len(batch["input_ids"])
            batch = {k: v.to(ctx.device) for k, v in batch.items()}
            if self.scheme.takes_item_count:  # counted as in training, so the two losses compare
                batch["num_items_in_batch"] = self.scheme.tokens(batch["labels"])
            loss = model(**batch, **self.scheme.no_cache).loss
            total += torch.stack([loss.detach().double() * rows, torch.tensor(float(rows), device=ctx.device)])
        if ctx.dist is not None:
            torch.distributed.all_reduce(total)
        loss_mean = float(total[0] / total[1])
        self.last_evaluation = loss_mean
        return {"loss": loss_mean, "perplexity": perplexity(loss_mean)}

    def report(self, step: int, entry: dict[str, Any]) -> None:
        self.log.append(entry)
        message = f"Step {step}/{self.max_steps}"
        if "loss" in entry:
            message += f" · loss {entry['loss']:.3f}"
        if "eval_loss" in entry:
            message += f" · eval loss {entry['eval_loss']:.3f} (ppl {entry['eval_perplexity']})"
        self.hooks.report(
            10 + 80 * step / max(1, self.max_steps),
            message,
            {"step": step, "max_steps": self.max_steps, "last": entry},
        )

    def evaluation_entry(self, step: int, loss: float) -> dict[str, Any]:
        assert self.source is not None
        self.evaluations.append(loss)
        return {
            "step": step,
            "eval_loss": round(loss, 4),
            "epoch": round(self.source.position, 4),
            "eval_perplexity": round(perplexity(round(loss, 4)), 2),
        }

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return None

    # -- saving ------------------------------------------------------------------------------------------------------

    def save(self, out_dir: Path, model: Any, weights: dict[str, torch.Tensor], ctx: ProgramContext) -> dict[str, Any]:
        params, run = self.params, self.hooks
        assert self.source is not None
        step = self.source.step
        trained = self.losses
        self.train_loss = sum(trained) / max(1, len(trained))
        self.report(
            step, {"step": step, "train_loss": round(self.train_loss, 4), "epoch": round(self.source.position, 4)}
        )
        if hasattr(self, "last_evaluation"):
            run.report(92, "Evaluating on the validation split", {})
            self.report(step, self.evaluation_entry(step, self.last_evaluation))
        run.report(95, "Saving model", {})
        if ctx.dist is not None and ctx.dist.strategy == "fsdp":  # ``model`` is sharded: rebuild it whole
            model, _ = lm._build_model(params, self.tok)
            model.load_state_dict(weights)
            model = model.to(ctx.device)
        elif self.lora is not None:
            adapter_dir = out_dir / "lora_adapter"
            model.save_pretrained(str(adapter_dir))
            if get_strategy(params.strategy).load_options:
                model = lm._merged_into_full_precision(adapter_dir, params, self.tok)
            else:
                model = model.merge_and_unload()
            self.lora["adapter_path"] = str(adapter_dir)
        if self.prompt is not None:
            save_prompt_model(cast(PromptedLM, model), out_dir)
        else:
            model.save_pretrained(str(out_dir), safe_serialization=True)
        self.tok.save_pretrained(str(out_dir))

        samples: list[dict[str, str]] = []
        if params.objective == "causal":
            prompts = params.sample_prompts or [" ".join(self.first_text.split()[:6])]
            try:
                samples = lm.generate_samples(model, self.tok, prompts)
            except (RuntimeError, ValueError, TypeError, IndexError) as exc:  # generation is a nice-to-have
                logger.warning("Sample generation failed: %s", exc)
                samples = [{"prompt": prompts[0], "output": f"(generation failed: {exc})"}]
        return {"samples": samples}


def _agreed(signal: str | None, ctx: ProgramContext) -> str | None:
    """The main process's signal on every process, so all of them take the same step."""
    if ctx.dist is None:
        return signal
    codes = (None, "paused", "stopped")
    box = torch.tensor([codes.index(signal) if signal in codes else 0], device=ctx.device)
    torch.distributed.broadcast(box, src=0)
    return codes[int(box.item())]


class _Update(Scheme):
    """One optimizer step from a window of micro-batches, weighted by the tokens each one predicts."""

    def __init__(self, program: LanguageProgram, ctx: ProgramContext) -> None:
        self.program, self.ctx = program, ctx
        self.accumulation = program.params.gradient_accumulation_steps

    def prepare(self, model: nn.Module, ctx: ProgramContext) -> nn.Module:
        from transformers.loss.loss_utils import LOSS_MAPPING, ForCausalLMLoss

        program = self.program
        program.ema = make_ema(model, program.params.extras.ema_decay)
        wrapped: Any = model
        inner: Any = wrapped.get_base_model() if hasattr(wrapped, "peft_config") else wrapped
        forward = inspect.signature(inner.forward).parameters.values()
        # No key/value cache while training or scoring: nothing generates from it, and it takes as much GPU memory as
        # a small model's weights. The saved config keeps its own setting, for generation later.
        self.no_cache = {"use_cache": False} if any(p.name == "use_cache" for p in forward) else {}
        # Causal models divide by the count they are given; masked ones take the argument and ignore it.
        self.takes_item_count = (
            any(p.kind == inspect.Parameter.VAR_KEYWORD for p in forward) and program.params.objective == "causal"
        )
        # The Trainer counted every label, not only the predicted ones, for a model that names no loss type (GPT-2
        # does not): its loss is a little under the mean. Kept, so runs compare with the ones it made.
        self.shifts_labels = LOSS_MAPPING.get(str(getattr(inner, "loss_type", None))) is ForCausalLMLoss
        return model

    def optimizer(self, model: nn.Module, params: ProgramParams) -> torch.optim.Optimizer:
        lr, decay = params.learning_rate, params.weight_decay
        multipliers = params.extras.lr_multipliers
        if params.optimizer not in ("adamw", "sgd", "adafactor") or (multipliers and params.optimizer != "adafactor"):
            return build_optimizer(params.optimizer, model, lr, decay, True, multipliers)
        if multipliers:
            raise ValueError("lr_multipliers is not available with adafactor; pick another optimizer")
        from torch import nn
        from transformers.trainer_pt_utils import get_parameter_names

        names: Any = get_parameter_names  # untyped in transformers
        decayed = set(names(model, [nn.LayerNorm], NO_DECAY_PATTERNS))
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        # Two groups, in this order: what a checkpoint's optimizer state expects.
        groups = [
            {"params": [p for n, p in named if n in decayed], "weight_decay": decay},
            {"params": [p for n, p in named if n not in decayed], "weight_decay": 0.0},
        ]
        if params.optimizer == "sgd":
            return torch.optim.SGD(groups, lr=lr)
        if params.optimizer == "adafactor":
            from transformers import optimization

            adafactor: Any = optimization.Adafactor  # untyped in transformers
            return cast(torch.optim.Optimizer, adafactor(groups, lr=lr, scale_parameter=False, relative_step=False))
        return torch.optim.AdamW(groups, lr=lr)

    def schedule(self, optimizer: torch.optim.Optimizer, total_steps: int) -> Any:
        from transformers import get_scheduler

        params = self.program.params
        return get_scheduler(
            SCHEDULES[params.scheduler],
            optimizer,
            num_warmup_steps=int(total_steps * params.warmup_ratio),
            num_training_steps=total_steps,
        )

    def update(self, turn: Turn) -> tuple[torch.Tensor, dict[str, Any]]:
        program, ctx, par = self.program, turn.ctx, turn.par
        assert program.source is not None
        if program.scaler is None:
            program.scaler = turn.amp.scaler
            kept = program.resumed.scaler if program.resumed else None
            if kept and program.scaler.is_enabled():
                program.scaler.load_state_dict(kept)
        step = program.source.step
        # Here rather than before training: the optimizer only takes the weights that are open when it is built.
        if program.unfreezing is not None and program.unfreezing.at(step):
            opened = program.unfreezing
            program.hooks.report(None, f"Training {opened.open} of {len(opened.groups)} groups of layers", {})
        window = [{k: v.to(ctx.device) for k, v in batch.items()} for batch in turn.batch]
        # Every token of the step counts the same, however the tokens fall into micro-batches and processes.
        counted = [self.tokens(batch["labels"]) for batch in window]
        items = torch.stack(counted).sum()
        world = ctx.dist.world_size if ctx.dist else 1
        if ctx.dist is not None:
            torch.distributed.all_reduce(items)
        total = torch.zeros((), device=ctx.device)
        for i, batch in enumerate(window):
            with par.accumulating(turn.model, i == len(window) - 1):
                with turn.amp.autocast():
                    if self.takes_item_count:
                        loss = turn.model(**batch, **self.no_cache, num_items_in_batch=items).loss * world
                    else:  # a loss that is the mean of its micro-batch
                        loss = turn.model(**batch, **self.no_cache).loss * (counted[i] / items.clamp(min=1)) * world
                # DeepSpeed divides by the accumulation itself.
                par.backward(turn.amp, loss * self.accumulation if par.engine is not None else loss, 1)
            total += loss.detach()
        program.learning_rate = float(turn.optimizer.param_groups[0]["lr"])
        norm = par.step(turn.amp, turn.optimizer, turn.scheduler, turn.parameters(), self.grad_clip)
        if par.engine is not None:
            norm = par.engine.get_global_grad_norm()
        program.grad_norm = norm
        program.source.taken()
        return total, {}

    def tokens(self, labels: torch.Tensor) -> torch.Tensor:
        scored = labels[..., 1:] if self.shifts_labels else labels
        return scored.ne(IGNORED_LABEL).sum()

    def after_step(self, model: nn.Module) -> None:
        if self.program.ema is not None:
            self.program.ema.update(model)
        self.program.look_at_controls(self.ctx)


class _LanguageConduct(Conduct):
    """A report every few steps, checkpoint folders in the Hugging Face layout, and the language-model run summary."""

    def __init__(self, program: LanguageProgram) -> None:
        super().__init__(
            error=ValueError,
            monitors=("eval_loss",),
            validation_prefix="eval_",
            record_name="training_summary.json",
        )
        self.program = program

    def start_message(self, parameters: int, params: ProgramParams, place: str) -> str:
        program = self.program
        counts = program.counts
        return (
            f"Training {program.model_source} ({counts['trainable']:,} trainable of {counts['total']:,} "
            f"params) for {program.max_steps} steps on {place}"
        )

    def epochs(self, params: ProgramParams) -> int:
        return self.program.max_steps

    def evaluate_due(self, epoch: int, stopped: bool) -> bool:
        return not stopped and epoch % self.program.eval_every == 0

    def record(self, epoch: int, step: int, means: dict[str, float]) -> dict[str, Any]:
        if "loss" in means:
            self.program.losses.append(_mean_over_processes(means["loss"]))
        return {"step": step}

    def epoch_report(self, record: dict[str, Any], step: int) -> tuple[str, dict[str, Any]]:
        program = self.program
        assert program.source is not None
        if step % program.log_every == 0:
            since = program.losses[program.logged_losses :]
            program.logged_losses = len(program.losses)
            entry: dict[str, Any] = {"step": step, "loss": round(sum(since) / len(since), 4)}
            if program.grad_norm is not None:
                entry["grad_norm"] = round(float(program.grad_norm), 4)
            entry["learning_rate"] = round(program.learning_rate, 4)
            entry["epoch"] = round(program.source.position, 4)
            program.report(step, entry)
        if "eval_loss" in record:
            program.report(step, program.evaluation_entry(step, record["eval_loss"]))
        return "", {}

    def checkpoint_due(self, epoch: int) -> bool:
        every = self.program.params.checkpoint_steps
        return epoch == self.program.max_steps or bool(every and epoch % every == 0)

    def write(self, at: LoopState) -> None:
        program = self.program
        assert program.source is not None
        state = {
            "epoch": program.source.position,
            "max_steps": program.max_steps,
            "eval_steps": program.eval_every,
            "log_history": (program.resumed.log if program.resumed else []) + program.log,
            "scaler": program.scaler.state_dict() if program.scaler is not None else None,
        }
        lm_checkpoint.save(at, program.tok, program.ema, state, program.params.save_total_limit)
        if at.par.is_main:
            at.hooks.checkpoint_saved()

    def read(self, at: LoopState, error: type[ValueError]) -> Path:
        program = self.program
        assert program.source is not None
        folder = lm_checkpoint.latest_checkpoint(program.params.resume_from)
        if folder is None:
            raise error(f"No checkpoint to resume from in {program.params.resume_from}")
        program.resumed = lm_checkpoint.load(at, folder, program.ema)
        at.step = at.epoch = program.resumed.step
        at.history = []
        program.source.resume(at.step, lambda: lm_checkpoint.load_rng(at, folder))
        return folder

    def load_final(self, model: nn.Module) -> None:
        if self.program.ema is not None:  # the final evaluation and the saved model use the averaged weights
            model.load_state_dict(self.program.ema.shadow)

    def final_weights(self, par: Any, model: Any) -> dict[str, Any]:
        return par.weights(model) if par.fsdp else {}  # the others save the model itself; no second copy of it

    def result(self, end: RunEnd) -> dict[str, Any]:
        program, params, run = self.program, self.program.params, end.result
        out_dir = end.out_dir
        stopped = program.signal == "stopped"
        target, early = _reached(params, program.evaluations)
        metrics: dict[str, Any] = {
            "train_loss": round(program.train_loss, 4),
            "steps": run["steps"],
            "train_seconds": round(end.train_seconds - program.paused_seconds, 1),
            "train_tokens": program.train_tokens,
        }
        if end.final:
            metrics["eval_loss"] = round(end.final["loss"], 4)
            metrics["eval_perplexity"] = round(perplexity(end.final["loss"]), 2)
        latest = lm_checkpoint.latest_checkpoint(out_dir)
        summary = {
            "model_path": str(out_dir),
            "output_path": str(out_dir),
            "objective": params.objective,
            "init": params.init,
            "base_model": program.model_source,
            "tokenizer": program.tok_source,
            "strategy": params.strategy,
            "lora": program.lora,
            "prompt": program.prompt,
            "unfrozen_groups": program.unfreezing.open if program.unfreezing else None,
            "gradient_checkpointing": params.gradient_checkpointing,
            "parameters": program.counts,
            "metrics": metrics,
            "stopped_early": stopped,
            "early_stopped": early,
            "target_met": target,
            "stop_reason": stop_reason(
                stopped=stopped, target_hit=target, early_stopped=early, has_target=bool(params.target_metric)
            ),
            "resumed_from": str(program.resumed.folder) if program.resumed else None,
            "checkpoint": str(latest) if stopped and latest else None,
            "precision": params.mixed_precision if "precision_note" not in run else "no",
            "optimizer": params.optimizer,
            "ema_decay": params.extras.ema_decay,
            **({"distributed": run["distributed"]} if run["distributed"] else {}),
            **({"precision_note": run["precision_note"]} if "precision_note" in run else {}),
            "determinism": run["determinism"],
            "history": program.log[-200:],
            "samples": end.extra["samples"],
            "params": {
                **{k: v for k, v in asdict(params).items() if k not in ("sample_prompts", "distributed")},
                "extras": params.extras.model_dump(),  # asdict leaves a pydantic model as it is, which is not JSON
            },
        }
        # A stopped run keeps its checkpoint so it can be resumed; with a retention policy the caller prunes instead.
        if not stopped and not params.keep_checkpoints:
            shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)
        return cast("dict[str, Any]", json.loads(json.dumps(summary, default=str)))

    def done_message(self, params: ProgramParams, stopped: bool) -> str:
        return ""  # the step's last report is its own

    def finish(self, par: Any) -> None:
        if par.ctx is not None:
            torch.distributed.barrier()  # rank 0 saves and samples; the others wait, then end together


def _reached(params: lm.LMTrainingParams, losses: list[float]) -> tuple[bool, bool]:
    """(the target was met, training stopped improving), over the validation losses of a run in order."""
    best, since = math.inf, 0
    for loss in losses:
        seen = {"eval_loss": loss, "eval_perplexity": perplexity(loss)}
        if params.target_metric and target_met(seen, params.target_metric, params.target_op, params.target_value):
            return True, False
        best, since = (loss, 0) if loss < best else (best, since + 1)
        if params.early_stopping_patience and since >= params.early_stopping_patience:
            return False, True
    return False, False


def _mean_over_processes(value: float) -> float:
    ctx = distributed.current()
    if ctx is None:
        return value
    box = torch.tensor([value], dtype=torch.float64, device=ctx.device)
    torch.distributed.all_reduce(box)
    return float(box.item()) / ctx.world_size
