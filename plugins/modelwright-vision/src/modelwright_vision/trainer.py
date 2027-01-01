"""Fine-tune a pretrained vision-language model on image-caption pairs (D24 §5).

The model is any Hugging Face image-text-to-text model that ships a processor with a chat template (LLaVA, SmolVLM,
Idefics...), loaded from a Hub id or a local folder. The vision encoder is frozen. LoRA adapters train the language
side's attention and MLP projections; the projector (the layers that map image features into the language model) is
trained too unless ``train_projector`` is off. The loss is next-token cross entropy on the caption tokens only: the
prompt, the image tokens and the padding are masked. After training the adapters are merged, so the saved folder
loads like the base model, and a few captions are generated as a sample.

With ``distributed`` set (strategy ``ddp``, ``num_processes`` > 1) the run is spawned across ranks, one per GPU: each
rank holds the model, takes its slice of every global batch (``batch_size`` is per rank), gradients are averaged by
DDP, and rank 0 evaluates, saves and reports. ``fsdp`` shards the whole model; ``deepspeed`` runs ZeRO stage 1 or 2
(optimizer state, and gradients, sharded; parameters whole). Both checkpoint and resume (every rank takes part; the output folder must be one all ranks reach; a DeepSpeed resume needs the same number of ranks) and save one whole model.

It trains on the generic loop (``ml/training/programs.py``), with one optimizer step as one of its epochs: every
``checkpoint_steps`` and when stopped it writes ``checkpoints/checkpoint-<step>`` (adapter, projector, optimizer,
scheduler, step), and ``resume_from`` continues from the newest one. Progress, pause and stop go through ``RunHooks``.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from backend.core.engines.ml.modalities.data import split_seed
from backend.core.engines.ml.modalities.image_text.data import Pair
from backend.core.engines.ml.modalities.image_text.featurize import split_of
from backend.core.engines.ml.modalities.image_text.vlm import PairBatcher, VLMTrainingParams
from backend.core.engines.ml.modalities.multimodal.pairs import vlm_pairs
from backend.core.engines.ml.modalities.text.trainer import latest_checkpoint
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.conduct import Conduct, LoopState, RunEnd
from backend.core.engines.ml.training.loop_parts import Scheme
from backend.core.engines.ml.training.programs import (
    ProgramContext,
    ProgramParams,
    ProgramSetup,
    train_with_loop,
)
from backend.core.engines.ml.training.targets import TargetOp, stop_reason

if TYPE_CHECKING:
    import torch.nn as nn

logger = logging.getLogger(__name__)

VISION_WORDS = ("vision", "visual", "image_encoder", "patch_embed")
PROJECTOR_WORDS = ("projector", "connector", "merger")
LORA_PREFERRED = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "qkv_proj", "c_attn")
MIN_IMAGES_FOR_VALIDATION_SPLIT = 5
ADAPTER_DIR, PROJECTOR_FILE, OPTIMIZER_FILE, STATE_FILE = "adapter", "projector.pt", "optimizer.pt", "state.json"
SHARDED = ("fsdp", "deepspeed")  # strategies whose checkpoint every rank takes part in
SCHEDULERS = ("linear", "cosine", "constant")


def _side(name: str) -> str:
    low = name.lower()
    if any(w in low for w in VISION_WORDS):
        return "vision"
    if any(w in low for w in PROJECTOR_WORDS):
        return "projector"
    return "language"


def lora_targets(model: nn.Module) -> list[str]:
    """Full names of the language side's attention and MLP projections (never the vision tower or the output head)."""
    import torch.nn as nn

    linear = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and _side(n) == "language"]
    preferred = [n for n, _ in linear if n.split(".")[-1] in LORA_PREFERRED]
    return preferred or [n for n, _ in linear if "lm_head" not in n and "embed_out" not in n]


def _counts(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def _split(params: VLMTrainingParams) -> tuple[list[Pair], list[Pair]]:
    train = vlm_pairs(Path(params.dataset_path), "train")
    try:
        val = vlm_pairs(Path(params.dataset_path), "validation")
    except ValueError:
        val = []
    if not val and params.validation_split > 0 and len({p.image for p in train}) >= MIN_IMAGES_FOR_VALIDATION_SPLIT:
        seed = split_seed(params.data_seed, params.seed)
        held = {p.image for p in train if split_of(p.image.name, params.validation_split, seed) == "validation"}
        val = [p for p in train if p.image in held]
        train = [p for p in train if p.image not in held]
    if not train:
        raise ValueError(f"No training pairs in {params.dataset_path}")
    return train, val


def _stream(pairs: list[Pair], batch_size: int, seed: int, rank: int = 0, world: int = 1) -> Any:
    """Micro-batches forever: each epoch a fresh seeded shuffle, so a resumed run sees the same order.

    With ``world`` ranks every rank walks the same shuffle in global batches of ``batch_size * world`` and takes its
    own slice; a short last batch is filled from the start of the shuffle so every rank always gets a full batch."""
    import torch

    epoch = 0
    width = batch_size * world
    while True:
        order = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
        for start in range(0, len(order), width):
            chosen = order[start : start + width]
            if world > 1:
                while len(chosen) < width:
                    chosen += order[: width - len(chosen)]
                chosen = chosen[rank * batch_size : (rank + 1) * batch_size]
            yield epoch, [pairs[i] for i in chosen]
        epoch += 1


def _save_checkpoint(
    model: Any,
    optimizer: Any,
    scheduler: Any,
    step: int,
    root: Path,
    limit: int | None,
    history: list[dict[str, Any]],
    ctx: Any = None,
    engine: Any = None,
) -> Path:
    """Write ``checkpoint-<step>``. Single process and DDP: rank 0 calls it. FSDP and DeepSpeed: every rank calls it
    (the state is sharded), and rank 0 writes the step, the history and removes old checkpoints."""
    import torch

    from backend.core.engines.ml.training import distributed

    strategy = ctx.strategy if ctx is not None else "none"
    target = root / f"checkpoint-{step}"
    target.mkdir(parents=True, exist_ok=True)
    if strategy == "fsdp":
        distributed.save_fsdp_state(model, optimizer, scheduler, target, ctx)
    elif strategy == "deepspeed":
        distributed.save_deepspeed_state(engine, target)
    else:
        model.save_pretrained(str(target / ADAPTER_DIR))
        projector = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n}
        torch.save(projector, target / PROJECTOR_FILE)
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, target / OPTIMIZER_FILE)
    if ctx is not None and strategy in SHARDED:
        torch.distributed.barrier()  # every shard is written before the step file says the checkpoint is whole
    if ctx is None or ctx.rank == 0:
        saved = {
            "step": step,
            "history": history[-200:],
            "strategy": strategy,
            "world_size": ctx.world_size if ctx else 1,
        }
        (target / STATE_FILE).write_text(json.dumps(saved), encoding="utf-8")
        if limit:
            found = sorted(
                (p for p in root.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()),
                key=lambda p: int(p.name.split("-")[-1]),
            )
            for old in found[:-limit]:
                shutil.rmtree(old, ignore_errors=True)
    return target


def _load_checkpoint(
    model: Any, optimizer: Any, scheduler: Any, folder: Path, ctx: Any = None, engine: Any = None
) -> tuple[int, list[dict[str, Any]]]:
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    from backend.core.engines.ml.training import distributed

    strategy = ctx.strategy if ctx is not None else "none"
    saved = json.loads((folder / STATE_FILE).read_text(encoding="utf-8"))
    written = saved.get("strategy", "none")
    if (written in SHARDED or strategy in SHARDED) and written != strategy:
        raise ValueError(
            f"{folder.name} was written by a '{written}' run; resume it with the same distributed strategy "
            f"(this run uses '{strategy}')"
        )
    if strategy == "deepspeed" and ctx is not None and int(saved.get("world_size", ctx.world_size)) != ctx.world_size:
        raise ValueError(
            f"{folder.name} was written by {saved['world_size']} processes; a DeepSpeed run resumes with the same "
            f"number (this run has {ctx.world_size})"
        )
    if strategy == "fsdp":
        distributed.load_fsdp_state(model, optimizer, scheduler, folder)
    elif strategy == "deepspeed":
        distributed.load_deepspeed_state(engine, folder)
    else:
        set_peft_model_state_dict(model, load_file(str(folder / ADAPTER_DIR / "adapter_model.safetensors")))
        params = dict(model.named_parameters())
        with torch.no_grad():
            for name, value in torch.load(folder / PROJECTOR_FILE, map_location="cpu", weights_only=True).items():
                if name in params:
                    params[name].copy_(value)
        state = torch.load(folder / OPTIMIZER_FILE, map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
    return int(saved["step"]), list(saved.get("history") or [])


def _unsharded(params: VLMTrainingParams, lora_config: Any, state: dict[str, Any], device: Any) -> Any:
    """A whole, unsharded PEFT model holding the trained weights gathered from a Fully Sharded run (rank 0 saves and
    samples from it, as a single-process run would)."""
    from peft import get_peft_model
    from transformers import AutoModelForImageTextToText

    base: Any = AutoModelForImageTextToText.from_pretrained(params.model_name)
    rebuilt = get_peft_model(base, lora_config)
    rebuilt.load_state_dict(state)
    return rebuilt.to(device)


def train_vlm(params: VLMTrainingParams, hooks: RunHooks | None = None) -> dict[str, Any]:
    """Train the model; with ``params.distributed`` set, across one process per GPU (of every node: run the same step on
    each machine with its own ``node_rank``, the shared ``master_addr``/``master_port`` and an output folder all nodes reach)."""
    from backend.core.engines.ml.training import parallel

    cfg = params.distributed
    if cfg.is_distributed and cfg.distributed_strategy == "deepspeed" and params.mixed_precision == "fp16":
        raise ValueError("DeepSpeed runs here use bf16 or fp32; fp16 needs DeepSpeed's own loss scaling (not built)")
    return parallel.start(_train_vlm, params, cfg, hooks or RunHooks())


def _train_vlm(params: VLMTrainingParams, hooks: RunHooks) -> dict[str, Any]:
    """One rank: the fine-tuning as a program of the generic loop, where one optimizer step is one epoch."""
    if params.scheduler not in SCHEDULERS:
        raise ValueError(f"Unknown scheduler {params.scheduler!r}; use one of {', '.join(SCHEDULERS)}")
    if params.mixed_precision not in ("no", "bf16", "fp16"):
        raise ValueError(f"Unknown mixed_precision {params.mixed_precision!r}; use no, bf16 or fp16")
    if not params.model_name:
        raise ValueError("Set the pretrained vision-language model (a Hub id or a local folder)")
    return train_with_loop(VLMProgram(params), _loop_params(params), hooks)


def _loop_params(params: VLMTrainingParams) -> ProgramParams:
    return ProgramParams(
        program="image_captioning",
        dataset_path=params.dataset_path,
        output_dir=params.output_dir,
        learning_rate=params.learning_rate,
        weight_decay=params.weight_decay,
        batch_size=params.batch_size,
        scheduler=params.scheduler,
        grad_clip=params.grad_clip,
        seed=params.seed,
        data_seed=params.data_seed,
        device=params.device,
        mixed_precision=params.mixed_precision,
        gradient_accumulation_steps=params.gradient_accumulation_steps,
        validation_split=params.validation_split,
        resume_from=params.resume_from or "",
        distributed=params.distributed,
        early_stopping_patience=params.early_stopping_patience,
        target_metric=params.target_metric,
        target_op=cast("TargetOp", params.target_op),
        target_value=params.target_value,
    )


class _Batches:
    """The loop's source: one optimizer step's micro-batches, from the endless stream of this rank's pairs."""

    def __init__(self, stream: Any, accumulation: int) -> None:
        self.stream, self.accumulation = stream, accumulation

    def __len__(self) -> int:
        return self.accumulation

    def set_epoch(self, epoch: int) -> None:
        return None

    def batches(self, model: Any) -> Any:
        return (next(self.stream)[1] for _ in range(self.accumulation))

    def skip(self, steps: int) -> None:
        """Pass over the batches an earlier run consumed."""
        for _ in range(steps * self.accumulation):
            next(self.stream)

    def state_dict(self) -> dict[str, Any]:
        return {}  # the step says where the stream is

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return None


class VLMProgram:
    """LoRA (and the projector) of a pretrained image-text-to-text model learning captions."""

    def __init__(self, params: VLMTrainingParams) -> None:
        self.params = params
        self.scheduler: Any = None
        self.last_loss = math.nan

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor

        params, run = self.params, ctx.hooks
        Path(params.output_dir).mkdir(parents=True, exist_ok=True)
        run.report(2, "Loading dataset", {})
        self.train_pairs, self.val_pairs = _split(params)

        run.report(5, f"Loading {params.model_name}", {})
        self.processor: Any = cast("Any", AutoProcessor).from_pretrained(params.model_name)
        model: Any = AutoModelForImageTextToText.from_pretrained(params.model_name)
        for p in model.parameters():
            p.requires_grad = False
        self.targets = lora_targets(model)
        if not self.targets:
            raise ValueError(f"{params.model_name} has no language-side linear layers LoRA can adapt")
        self.lora_config = LoraConfig(
            r=params.lora_r,
            lora_alpha=params.lora_alpha,
            lora_dropout=params.lora_dropout,
            target_modules=self.targets,
        )
        model = get_peft_model(model, self.lora_config)
        if params.train_projector:
            for name, p in model.named_parameters():
                if _side(name) == "projector" and "lora_" not in name:
                    p.requires_grad = True
        self.counts = _counts(model)
        self.batcher = PairBatcher(self.processor, model.get_base_model(), params.prompt, params.max_length)
        if ctx.dist is not None and ctx.dist.strategy in SHARDED:
            # FSDP2 swaps every parameter for a sharded one in place and wants one dtype per shard group, as ZeRO's
            # flat buffers do: held in fp32 while sharded (the model saved afterwards is rebuilt in its original
            # dtypes, see _unsharded); bf16 is applied by autocast
            model.float()

        world = ctx.dist.world_size if ctx.dist else 1
        per_step = params.batch_size * params.gradient_accumulation_steps * world
        planned = math.ceil(math.ceil(len(self.train_pairs) / per_step) * params.num_epochs)
        steps = min(planned, params.max_steps) if params.max_steps > 0 else planned
        self.max_steps = max(1, steps)
        self.eval_every = max(1, self.max_steps // 5)
        return ProgramSetup(model, self.train_pairs, val_set=self.val_pairs or None)

    def data_source(self, setup: ProgramSetup, ctx: ProgramContext) -> _Batches:
        rank, world = (ctx.dist.rank, ctx.dist.world_size) if ctx.dist else (0, 1)
        stream = _stream(self.train_pairs, self.params.batch_size, self.params.seed, rank, world)
        self.batches = _Batches(stream, self.params.gradient_accumulation_steps)
        return self.batches

    def learning_scheme(self, ctx: ProgramContext) -> Scheme:
        return _Warmup(self)

    def conduct(self) -> Conduct:
        return _VLMConduct(self)

    def step(self, model: Any, batch: Any, ctx: ProgramContext) -> tuple[Any, dict[str, float]]:
        inputs = {k: v.to(ctx.device) for k, v in self.batcher.batch(batch).items()}
        return model(**inputs).loss, {}

    def agreed(self, value: float, ctx: ProgramContext) -> float:
        """Rank 0's value on every rank, so all ranks take the same decisions."""
        if ctx.dist is None:
            return value
        import torch
        import torch.distributed as dist

        box = torch.tensor([value], dtype=torch.float64, device=ctx.device)
        dist.broadcast(box, src=0)
        return float(box.item())

    def evaluate(self, model: Any, val_set: Any, ctx: ProgramContext) -> dict[str, float]:
        import torch

        # Rank 0 scores the validation split and shares the loss; a sharded (FSDP) model needs every rank.
        total, n = 0.0, 0
        if ctx.dist is None or ctx.dist.rank == 0 or ctx.dist.strategy == "fsdp":
            for i in range(0, len(val_set), self.params.batch_size):
                chunk = val_set[i : i + self.params.batch_size]
                inputs = {k: v.to(ctx.device) for k, v in self.batcher.batch(chunk).items()}
                with torch.no_grad():
                    loss = model(**inputs).loss
                total += float(loss) * len(chunk)
                n += len(chunk)
        loss_mean = self.agreed(total / max(1, n), ctx)
        return {"loss": round(loss_mean, 4), "perplexity": round(math.exp(min(20, loss_mean)), 2)}

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return None

    def save(
        self, out_dir: Path, model: Any, weights: dict[str, Any], ctx: ProgramContext
    ) -> dict[str, Any]:
        params = self.params
        if ctx.dist is not None and ctx.dist.strategy == "fsdp":
            model = _unsharded(params, self.lora_config, weights, ctx.device)
        ctx.hooks.report(95, "Saving model", {})
        model.save_pretrained(str(out_dir / "lora_adapter"))
        merged = model.merge_and_unload()
        merged.eval()
        merged.save_pretrained(str(out_dir), safe_serialization=True)
        self.processor.save_pretrained(str(out_dir))

        samples: list[dict[str, str]] = []
        for pair in (self.val_pairs or self.train_pairs)[: params.sample_count]:
            try:
                samples.append(
                    {
                        "image": pair.image.name,
                        "reference": pair.caption,
                        "prediction": self.batcher.generate(merged, pair, params.max_new_tokens, ctx.device),
                    }
                )
            except (RuntimeError, ValueError, TypeError, IndexError) as exc:  # sampling is a nice-to-have
                logger.warning("Caption sampling failed: %s", exc)
                samples.append(
                    {"image": pair.image.name, "reference": pair.caption, "prediction": f"(generation failed: {exc})"}
                )
        return {"samples": samples}


class _Warmup(Scheme):
    """The run's schedule with a warm-up, as transformers builds it."""

    def __init__(self, program: VLMProgram) -> None:
        self.program = program

    def schedule(self, optimizer: Any, total_steps: int) -> Any:
        from transformers import get_scheduler

        params = self.program.params
        self.program.scheduler = get_scheduler(
            params.scheduler,
            optimizer,
            num_warmup_steps=int(total_steps * params.warmup_ratio),
            num_training_steps=total_steps,
        )
        return self.program.scheduler


class _VLMConduct(Conduct):
    """A record per step, checkpoint folders of the adapter and projector, and the vision-language run summary."""

    def __init__(self, program: VLMProgram) -> None:
        super().__init__(
            error=ValueError,
            monitors=("eval_loss",),
            validation_prefix="eval_",
            record_name="training_summary.json",
        )
        self.program = program
        self.ctx: ProgramContext | None = None
        self.resumed: Path | None = None

    def start_message(self, parameters: int, params: ProgramParams, place: str) -> str:
        counts = self.program.counts
        return (
            f"Training {counts['trainable']:,} of {counts['total']:,} parameters for "
            f"{self.program.max_steps} steps on {place}"
        )

    def epochs(self, params: ProgramParams) -> int:
        return self.program.max_steps

    def evaluate_due(self, epoch: int, stopped: bool) -> bool:
        return not stopped and (epoch % self.program.eval_every == 0 or epoch == self.program.max_steps)

    def record(self, epoch: int, step: int, means: dict[str, float]) -> dict[str, Any]:
        if "loss" not in means:
            return {"step": step}
        from backend.core.engines.ml.training import distributed

        ctx = distributed.current()
        loss = means["loss"]
        if ctx is not None:  # the mean over ranks, for the reported loss
            loss = _mean_over_ranks(loss, ctx)
        return {"step": step, "loss": round(loss, 4), "lr": self.program.scheduler.get_last_lr()[0]}

    def epoch_report(self, record: dict[str, Any], step: int) -> tuple[str, dict[str, Any]]:
        self.program.last_loss = record["loss"]
        message = f"Step {step}/{self.program.max_steps} · loss {record['loss']:.3f}"
        if "eval_loss" in record:
            message += f" · eval loss {record['eval_loss']:.3f}"
        return message, {"step": step, "max_steps": self.program.max_steps, "last": record}

    def checkpoint_due(self, epoch: int) -> bool:
        every = self.program.params.checkpoint_steps
        return bool(every) and epoch % every == 0 and epoch < self.program.max_steps

    def write(self, at: LoopState) -> None:
        ctx = at.par.ctx
        if not (at.par.is_main or (ctx is not None and ctx.strategy in SHARDED)):
            return
        _save_checkpoint(
            at.model,
            at.optimizer,
            at.scheduler,
            at.step,
            at.out_dir / "checkpoints",
            self.program.params.save_total_limit,
            at.history,
            ctx,
            at.par.engine,
        )
        at.hooks.checkpoint_saved()

    def read(self, at: LoopState, error: type[ValueError]) -> Path:
        resume_from = self.program.params.resume_from
        resumed = latest_checkpoint(resume_from)
        if resumed is None:
            raise error(f"No checkpoint to resume from in {resume_from} (it keeps one only when stopped)")
        at.step, at.history = _load_checkpoint(
            at.model, at.optimizer, at.scheduler, resumed, at.par.ctx, at.par.engine
        )
        at.epoch = at.step
        self.program.batches.skip(at.step)
        at.hooks.report(8, f"Resuming from step {at.step}", {})
        self.resumed = resumed
        return resumed

    def final_weights(self, par: Any, model: Any) -> dict[str, Any]:
        return par.weights(model) if par.fsdp else {}  # the others save the model itself; no second copy of it

    def result(self, end: RunEnd) -> dict[str, Any]:
        program, params, run = self.program, self.program.params, end.result
        out_dir = end.out_dir
        last = program.last_loss
        metrics: dict[str, Any] = {
            "train_loss": None if math.isnan(last) else round(last, 4),
            "steps": run["steps"],
            "train_seconds": round(end.train_seconds, 1),
        }
        metrics.update({f"eval_{name}": value for name, value in end.final.items()})
        stopped = run["stopped_early"]
        early, target = run.get("early_stopped", False), run.get("target_met", False)
        latest = latest_checkpoint(out_dir)
        summary = {
            "model_path": str(out_dir),
            "output_path": str(out_dir),
            "task": "image_captioning",
            "base_model": params.model_name,
            "strategy": "lora",
            "lora": {
                "target_modules": program.targets,
                "r": params.lora_r,
                "alpha": params.lora_alpha,
                "adapter_path": str(out_dir / "lora_adapter"),
                "train_projector": params.train_projector,
            },
            "parameters": program.counts,
            "metrics": metrics,
            "stopped_early": stopped,
            "early_stopped": early,
            "target_met": target,
            "stop_reason": stop_reason(
                stopped=stopped, target_hit=target, early_stopped=early, has_target=bool(params.target_metric)
            ),
            "resumed_from": str(self.resumed) if self.resumed else None,
            "checkpoint": str(latest) if stopped and latest else None,
            "precision": run["precision"],
            **({"precision_note": run["precision_note"]} if "precision_note" in run else {}),
            "pairs": {"train": len(program.train_pairs), "validation": len(program.val_pairs)},
            "history": end.history[-200:],
            "samples": end.extra["samples"],
            "params": {**asdict(params), "distributed": params.distributed.model_dump()},
            "distributed": run["distributed"],
        }
        if not stopped and not params.keep_checkpoints:
            shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)
        return summary

    def done_message(self, params: ProgramParams, stopped: bool) -> str:
        return ""  # the step's last report is its own

    def finish(self, par: Any) -> None:
        if par.ctx is not None:
            import torch.distributed as dist

            dist.barrier()  # rank 0 saves and samples; the others wait, then end together


def _mean_over_ranks(value: float, ctx: Any) -> float:
    import torch
    import torch.distributed as dist

    box = torch.tensor([value], dtype=torch.float64, device=ctx.device)
    dist.all_reduce(box)
    return float(box.item()) / ctx.world_size
