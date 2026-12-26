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

The loop is written out (no ``Trainer``) so stop, pause and resume behave as in the other trainers: every
``checkpoint_steps`` and when stopped it writes ``checkpoints/checkpoint-<step>`` (adapter, projector, optimizer,
scheduler, step), and ``resume_from`` continues from the newest one. Progress, pause and stop go through ``RunHooks``.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from backend.core.engines.ml.modalities.data import split_seed
from backend.core.engines.ml.modalities.image_text.data import Pair
from backend.core.engines.ml.modalities.image_text.featurize import split_of
from backend.core.engines.ml.modalities.multimodal.pairs import PROMPT_KEY, vlm_pairs
from backend.core.engines.ml.modalities.text.trainer import latest_checkpoint
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.runtime.vlm_runtime import DEFAULT_PROMPT, caption_images, chat_messages
from backend.core.engines.ml.training.options import DistributedConfig
from backend.core.engines.ml.training.targets import stop_reason, target_met

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

logger = logging.getLogger(__name__)

VISION_WORDS = ("vision", "visual", "image_encoder", "patch_embed")
PROJECTOR_WORDS = ("projector", "connector", "merger")
LORA_PREFERRED = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "qkv_proj", "c_attn")
MIN_IMAGES_FOR_VALIDATION_SPLIT = 5
ADAPTER_DIR, PROJECTOR_FILE, OPTIMIZER_FILE, STATE_FILE = "adapter", "projector.pt", "optimizer.pt", "state.json"
SHARDED = ("fsdp", "deepspeed")  # strategies whose checkpoint every rank takes part in
SCHEDULERS = ("linear", "cosine", "constant")


@dataclass
class VLMTrainingParams:
    dataset_path: str
    output_dir: str
    model_name: str  # a Hub id or a local folder with the model and its processor
    prompt: str = DEFAULT_PROMPT  # what the user asks; the caption is the answer
    learning_rate: float = 1e-4
    num_epochs: float = 1.0
    max_steps: int = 200  # 0 = epochs decide
    batch_size: int = 4
    gradient_accumulation_steps: int = 1
    max_length: int = 64  # caption tokens kept
    weight_decay: float = 0.0
    warmup_ratio: float = 0.05
    scheduler: str = "cosine"  # linear | cosine | constant
    grad_clip: float = 1.0  # 0 = off
    mixed_precision: str = "no"  # no | bf16 | fp16 (GPU only)
    seed: int = 42
    data_seed: int | None = None  # the validation split (None = seed)
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    train_projector: bool = True
    validation_split: float = 0.1  # used when the dataset has no validation split; carved out by image
    early_stopping_patience: int = 0  # evaluations without a lower eval loss (0 = off)
    target_metric: str = ""  # eval_loss | eval_perplexity
    target_op: str = "<="
    target_value: float = 0.0
    checkpoint_steps: int = 0  # 0 = checkpoint only when stopped
    save_total_limit: int | None = 2  # None = no rotation (a retention policy prunes instead)
    keep_checkpoints: bool = False  # keep checkpoints/ after a completed run
    resume_from: str | None = None  # an earlier output_dir: continue from its newest checkpoint
    sample_count: int = 3  # captions generated after training
    max_new_tokens: int = 32
    device: str = "auto"  # auto | cpu | cuda
    distributed: DistributedConfig = field(default_factory=DistributedConfig)  # ddp over several GPUs; not fsdp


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


class PairBatcher:
    """Turns pairs into model inputs: a chat of (image, prompt) answered by the caption, loss on the caption only."""

    def __init__(self, processor: Any, model: Any, prompt: str, max_length: int) -> None:
        self.processor, self.prompt, self.max_length = processor, prompt, max_length
        self.tokenizer = processor.tokenizer
        cfg = getattr(model.config, "image_token_id", None) or getattr(model.config, "image_token_index", None)
        self.image_token_id = cfg
        self.tokenizer.padding_side = "right"

    def _prompt_of(self, pair: Pair) -> str:
        """The row's own prompt (a multimodal example's text parts) or the run's."""
        return str(pair.extra.get(PROMPT_KEY) or self.prompt)

    def _caption(self, caption: str) -> str:
        ids = self.tokenizer(caption, add_special_tokens=False)["input_ids"][: self.max_length]
        return str(self.tokenizer.decode(ids))

    def _images(self, pairs: list[Pair]) -> list[Any]:
        from PIL import Image

        images = []
        for pair in pairs:
            with Image.open(pair.image) as img:
                images.append(img.convert("RGB"))
        return images

    def batch(self, pairs: list[Pair]) -> dict[str, torch.Tensor]:
        images = self._images(pairs)
        full = [
            self.processor.apply_chat_template(
                chat_messages(self._prompt_of(p), self._caption(p.caption)), add_generation_prompt=False
            )
            for p in pairs
        ]
        asked = [
            self.processor.apply_chat_template(chat_messages(self._prompt_of(p)), add_generation_prompt=True)
            for p in pairs
        ]
        inputs = self.processor(images=images, text=full, return_tensors="pt", padding=True)
        prompt_len = self.processor(images=images, text=asked, return_tensors="pt", padding=True)["attention_mask"].sum(
            1
        )
        labels = inputs["input_ids"].clone()
        for row, n in enumerate(prompt_len.tolist()):
            labels[row, :n] = -100
        labels[inputs["attention_mask"] == 0] = -100
        if self.image_token_id is not None:
            labels[inputs["input_ids"] == self.image_token_id] = -100
        inputs["labels"] = labels
        return dict(inputs)

    def generate(self, model: Any, pair: Pair, max_new_tokens: int, device: Any) -> str:
        return caption_images(model, self.processor, self._images([pair]), self._prompt_of(pair), max_new_tokens)[0]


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
        saved = {"step": step, "history": history[-200:], "strategy": strategy, "world_size": ctx.world_size if ctx else 1}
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
    from backend.core.engines.ml.training import distributed

    if params.distributed.is_distributed:
        if params.distributed.distributed_strategy == "deepspeed" and params.mixed_precision == "fp16":
            raise ValueError("DeepSpeed runs here use bf16 or fp32; fp16 needs DeepSpeed's own loss scaling (not built)")
        if distributed.current() is None:
            return distributed.launch(_train_vlm, params, params.distributed, hooks or RunHooks())
    return _train_vlm(params, hooks or RunHooks())


def _train_vlm(params: VLMTrainingParams, hooks: RunHooks) -> dict[str, Any]:
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, get_scheduler

    from backend.core.engines.ml.training import distributed

    run = hooks
    ctx = distributed.current()
    rank, world = (ctx.rank, ctx.world_size) if ctx else (0, 1)
    is_main = rank == 0
    if params.scheduler not in SCHEDULERS:
        raise ValueError(f"Unknown scheduler {params.scheduler!r}; use one of {', '.join(SCHEDULERS)}")
    if params.mixed_precision not in ("no", "bf16", "fp16"):
        raise ValueError(f"Unknown mixed_precision {params.mixed_precision!r}; use no, bf16 or fp16")
    if not params.model_name:
        raise ValueError("Set the pretrained vision-language model (a Hub id or a local folder)")
    torch.manual_seed(params.seed)
    out_dir = Path(params.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_cuda = params.device == "cuda" or (params.device == "auto" and torch.cuda.is_available())
    device = ctx.device if ctx else torch.device("cuda" if use_cuda else "cpu")
    use_cuda = device.type == "cuda"
    precision_note = None
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(params.mixed_precision)
    if params.mixed_precision == "fp16" and not use_cuda:
        amp_dtype, precision_note = None, "fp16 needs a GPU; trained in fp32"

    run.report(2, "Loading dataset", {})
    train_pairs, val_pairs = _split(params)

    run.report(5, f"Loading {params.model_name}", {})
    processor: Any = cast("Any", AutoProcessor).from_pretrained(params.model_name)
    model: Any = AutoModelForImageTextToText.from_pretrained(params.model_name)
    for p in model.parameters():
        p.requires_grad = False
    targets = lora_targets(model)
    if not targets:
        raise ValueError(f"{params.model_name} has no language-side linear layers LoRA can adapt")
    lora_config = LoraConfig(
        r=params.lora_r, lora_alpha=params.lora_alpha, lora_dropout=params.lora_dropout, target_modules=targets
    )
    model = get_peft_model(model, lora_config)
    if params.train_projector:
        for name, p in model.named_parameters():
            if _side(name) == "projector" and "lora_" not in name:
                p.requires_grad = True
    model.to(device)
    counts = _counts(model)
    batcher = PairBatcher(processor, model.get_base_model(), params.prompt, params.max_length)
    is_fsdp = ctx is not None and ctx.strategy == "fsdp"
    is_ds = ctx is not None and ctx.strategy == "deepspeed"
    sharded = is_fsdp or is_ds  # every rank takes part in a checkpoint
    wrapped: Any = model  # what the forward pass goes through: the DDP wrapper or the sharded model on several ranks
    if is_ds:
        model.float()  # one dtype for ZeRO's flat buffers; bf16 is applied by autocast
    if is_fsdp and ctx is not None:
        # FSDP2 swaps every parameter for a sharded one in place, so it comes before the optimizer is built, and it
        # wants one dtype per shard group: a bf16 base model with fp32 LoRA weights is held in fp32 while sharded (the
        # model saved afterwards is rebuilt in its original dtypes, see _unsharded)
        model.float()
        wrapped = distributed.wrap_model(model, ctx)

    per_step = params.batch_size * params.gradient_accumulation_steps * world
    planned = math.ceil(math.ceil(len(train_pairs) / per_step) * params.num_epochs)
    max_steps = min(planned, params.max_steps) if params.max_steps > 0 else planned
    max_steps = max(1, max_steps)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=params.learning_rate, weight_decay=params.weight_decay)
    scheduler = get_scheduler(
        params.scheduler, optimizer, num_warmup_steps=int(max_steps * params.warmup_ratio), num_training_steps=max_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16 and use_cuda)
    engine: Any = None
    if is_ds:
        engine, optimizer, scheduler = distributed.deepspeed_engine(
            model, trainable, optimizer, scheduler, params.distributed.zero_stage,
            micro_batch=params.batch_size, accumulation=params.gradient_accumulation_steps, clip=params.grad_clip,
        )
        wrapped = engine

    start = 0
    history: list[dict[str, Any]] = []
    resumed = latest_checkpoint(params.resume_from) if params.resume_from else None
    if params.resume_from and resumed is None:
        raise ValueError(f"No checkpoint to resume from in {params.resume_from} (it keeps one only when stopped)")
    if resumed is not None:
        start, history = _load_checkpoint(model, optimizer, scheduler, resumed, ctx, engine)
        run.report(8, f"Resuming from step {start}", {})

    def agreed(value: float) -> float:
        """Rank 0's value on every rank, so all ranks take the same decisions."""
        if ctx is None:
            return value
        box = torch.tensor([value], dtype=torch.float64, device=device)
        dist.broadcast(box, src=0)
        return float(box.item())

    def evaluate() -> float:
        if ctx is not None and not is_main and not is_fsdp:
            return agreed(0.0)  # rank 0 scores the validation split and shares the loss (a sharded model needs every rank)
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(val_pairs), params.batch_size):
                chunk = val_pairs[i : i + params.batch_size]
                inputs = {k: v.to(device) for k, v in batcher.batch(chunk).items()}
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    loss = model(**inputs).loss
                total += float(loss) * len(chunk)
                n += len(chunk)
        model.train()
        return agreed(total / max(1, n))

    state: dict[str, Any] = {"stopped": False, "early": False, "target": False, "paused": 0.0}
    best, since = math.inf, 0
    eval_every = max(1, max_steps // 5)
    checkpoints = out_dir / "checkpoints"
    run.report(
        10,
        f"Training {counts['trainable']:,} of {counts['total']:,} parameters for {max_steps} steps on {device.type.upper()}",
        {},
    )
    if ctx is not None and not is_fsdp and not is_ds:
        wrapped = distributed.wrap_model(model, ctx)
    stream = _stream(train_pairs, params.batch_size, params.seed, rank, world)
    for _ in range(start * params.gradient_accumulation_steps):  # the batches an earlier run consumed
        next(stream)
    model.train()
    started = time.time()
    step, last_loss = start, math.nan
    while step < max_steps and not state["stopped"]:
        signal = run.control()
        if signal == "paused":
            t0 = time.time()
            run.report(None, "Training paused", {})
            while signal == "paused":
                time.sleep(0.5)
                signal = run.control()
            state["paused"] += time.time() - t0
            if signal != "stopped":
                run.report(None, "Training resumed", {})
        if signal == "stopped":
            state["stopped"] = True
            break
        accumulated = 0.0
        for micro in range(params.gradient_accumulation_steps):
            _, chunk = next(stream)
            inputs = {k: v.to(device) for k, v in batcher.batch(chunk).items()}
            last_micro = micro == params.gradient_accumulation_steps - 1
            # gradients are reduced across ranks on the backward of the last micro-batch only
            with distributed.accumulating(wrapped, ctx, last_micro):
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    raw_loss = wrapped(**inputs).loss
                loss = raw_loss / params.gradient_accumulation_steps
                if engine is not None:  # the engine divides by the accumulation steps and steps at the boundary
                    engine.backward(raw_loss)
                    engine.step()
                else:
                    scaler.scale(loss).backward()
            accumulated += float(loss.detach())
        if ctx is not None:  # the mean over ranks, for the reported loss
            box = torch.tensor([accumulated], dtype=torch.float64, device=device)
            dist.all_reduce(box)
            accumulated = float(box.item()) / world
        if engine is None:
            if params.grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, params.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        step += 1
        last_loss = accumulated
        entry: dict[str, Any] = {"step": step, "loss": round(accumulated, 4), "lr": scheduler.get_last_lr()[0]}
        if val_pairs and (step % eval_every == 0 or step == max_steps):
            eval_loss = evaluate()
            entry.update(eval_loss=round(eval_loss, 4), eval_perplexity=round(math.exp(min(20, eval_loss)), 2))
            seen = {"eval_loss": eval_loss, "eval_perplexity": math.exp(min(20, eval_loss))}
            if params.target_metric and target_met(seen, params.target_metric, params.target_op, params.target_value):
                state["target"] = True
            if eval_loss < best:
                best, since = eval_loss, 0
            else:
                since += 1
                if params.early_stopping_patience and since >= params.early_stopping_patience:
                    state["early"] = True
        history.append(entry)
        message = f"Step {step}/{max_steps} · loss {accumulated:.3f}" + (
            f" · eval loss {entry['eval_loss']:.3f}" if "eval_loss" in entry else ""
        )
        run.report(10 + 80 * step / max_steps, message, {"step": step, "max_steps": max_steps, "last": entry})
        if params.checkpoint_steps and step % params.checkpoint_steps == 0 and step < max_steps and (is_main or sharded):
            _save_checkpoint(
                model, optimizer, scheduler, step, checkpoints, params.save_total_limit, history, ctx, engine
            )
            run.checkpoint_saved()
        if state["target"] or state["early"]:
            break
    if state["stopped"] and (is_main or sharded):  # a checkpoint to resume from
        _save_checkpoint(model, optimizer, scheduler, step, checkpoints, params.save_total_limit, history, ctx, engine)
        run.checkpoint_saved()
    train_seconds = time.time() - started - state["paused"]

    metrics: dict[str, Any] = {
        "train_loss": round(last_loss, 4) if not math.isnan(last_loss) else None,
        "steps": step,
        "train_seconds": round(train_seconds, 1),
    }
    if val_pairs:
        run.report(92, "Evaluating on the validation split", {})
        eval_loss = evaluate()
        metrics.update(eval_loss=round(eval_loss, 4), eval_perplexity=round(math.exp(min(20, eval_loss)), 2))

    if is_fsdp:
        full = distributed.full_state_dict(model, ctx)  # a collective: every rank takes part
        if is_main:
            model = _unsharded(params, lora_config, full, device)
    if not is_main:
        dist.barrier()  # rank 0 saves and samples; the others wait, then end together
        return {}
    run.report(95, "Saving model", {})
    model.save_pretrained(str(out_dir / "lora_adapter"))
    merged = model.merge_and_unload()
    merged.eval()
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    processor.save_pretrained(str(out_dir))

    samples: list[dict[str, str]] = []
    for pair in (val_pairs or train_pairs)[: params.sample_count]:
        try:
            samples.append(
                {
                    "image": pair.image.name,
                    "reference": pair.caption,
                    "prediction": batcher.generate(merged, pair, params.max_new_tokens, device),
                }
            )
        except (RuntimeError, ValueError, TypeError, IndexError) as exc:  # sampling is a nice-to-have
            logger.warning("Caption sampling failed: %s", exc)
            samples.append(
                {"image": pair.image.name, "reference": pair.caption, "prediction": f"(generation failed: {exc})"}
            )

    summary = {
        "model_path": str(out_dir),
        "output_path": str(out_dir),
        "task": "image_captioning",
        "base_model": params.model_name,
        "strategy": "lora",
        "lora": {
            "target_modules": targets,
            "r": params.lora_r,
            "alpha": params.lora_alpha,
            "adapter_path": str(out_dir / "lora_adapter"),
            "train_projector": params.train_projector,
        },
        "parameters": counts,
        "metrics": metrics,
        "stopped_early": state["stopped"],
        "early_stopped": state["early"],
        "target_met": state["target"],
        "stop_reason": stop_reason(
            stopped=state["stopped"],
            target_hit=state["target"],
            early_stopped=state["early"],
            has_target=bool(params.target_metric),
        ),
        "resumed_from": str(resumed) if resumed else None,
        "checkpoint": str(latest_checkpoint(out_dir)) if state["stopped"] and latest_checkpoint(out_dir) else None,
        "precision": params.mixed_precision if not precision_note else "no",
        **({"precision_note": precision_note} if precision_note else {}),
        "pairs": {"train": len(train_pairs), "validation": len(val_pairs)},
        "history": history[-200:],
        "samples": samples,
        "params": {**asdict(params), "distributed": params.distributed.model_dump()},
        "distributed": distributed.summary(params.distributed) if ctx else None,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if not state["stopped"] and not params.keep_checkpoints:
        shutil.rmtree(checkpoints, ignore_errors=True)
    if ctx is not None:
        dist.barrier()
    return summary
