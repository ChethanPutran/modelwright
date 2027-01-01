"""
Train or fine-tune a language model on a text dataset, on CPU or GPU.

    objective "causal"  next-token prediction (GPT-style; can generate text)
    objective "masked"  masked-token prediction (BERT-style encoders)

    init "pretrained"   start from a Hugging Face model name or local model dir
    init "scratch"      build a small model from a config, using a tokenizer
                        from the tokenization stage (or the base model's)

    strategy "full"     update all weights
    strategy "lora"     train low-rank adapters (peft), merged before saving
    strategy "prompt_tuning", "prefix_tuning" and those of plugins (QLoRA): see ``adapters``

Progress, pause and stop go through a `RunHooks` object so the caller (the
pipeline handler) can report live metrics and honour user controls.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.runtime.prompt_runtime import PromptedLM, refuse_prompt_model, save_prompt_model
from backend.core.engines.ml.runtime.records import resolve_split
from backend.core.engines.ml.training.optim import EMA, build_optimizer, determinism, make_ema
from backend.core.engines.ml.training.options import OPTIMIZER_NAMES, DistributedConfig, OptimExtras
from backend.core.engines.ml.training.targets import stop_reason, target_met
from backend.core.engines.ml.training.unfreeze import Unfreezing

from .adapters import PROMPTS, get_strategy, load_options, with_prompt
from .corpus import load_texts

if TYPE_CHECKING:
    import torch.nn as nn
    from datasets import Dataset
    from peft import PeftModel
    from transformers import PretrainedConfig, PreTrainedModel, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

CAUSAL_TYPES = {"gpt", "gpt2", "causal", "llama", "opt", "generation", "clm"}
MASKED_TYPES = {"bert", "roberta", "distilbert", "masked", "mlm", "encoder"}
DEFAULT_CAUSAL_MODEL = "distilgpt2"
DEFAULT_MASKED_MODEL = "distilbert-base-uncased"
EMA_FILE = "ema.pt"
MIN_TEXTS_FOR_VALIDATION_SPLIT = 5  # fewer training texts than this: no validation split is carved out


@dataclass
class LMTrainingParams:
    dataset_path: str
    output_dir: str
    objective: str = "causal"  # causal | masked
    init: str = "pretrained"  # pretrained | scratch
    model_name: str = ""  # HF id or local dir (pretrained), or tokenizer source (scratch)
    tokenizer_path: str | None = None  # tokenizer stage output (scratch, or override)
    strategy: str = "full"  # any of adapters.STRATEGIES
    # scratch model size (GPT-2 / BERT config)
    n_layer: int = 2
    n_head: int = 4
    n_embd: int = 128
    # optimisation
    learning_rate: float = 5e-4
    num_epochs: float = 1.0
    max_steps: int = 200  # 0 = no cap (epochs decide)
    batch_size: int = 8
    gradient_accumulation_steps: int = 1
    max_length: int = 128
    weight_decay: float = 0.0
    warmup_ratio: float = 0.05
    seed: int = 42
    optimizer: str = "adamw"  # any of ml.training.options.OPTIMIZER_NAMES
    scheduler: str = "linear"  # linear | cosine | constant (after warmup)
    grad_clip: float = 1.0  # 0 = off
    mixed_precision: str = "no"  # no | fp16 (GPU only) | bf16
    extras: OptimExtras = field(default_factory=OptimExtras)  # EMA, per-group learning rates, determinism
    early_stopping_patience: int = 0  # evaluations without a lower eval loss (0 = off)
    target_metric: str = ""  # eval_loss | eval_perplexity: stop once it reaches target_value (empty = no target)
    target_op: str = "<="
    target_value: float = 0.0
    checkpoint_steps: int = 0  # 0 = checkpoint only when stopped
    save_total_limit: int | None = 2  # None = no rotation (a retention policy prunes instead)
    keep_checkpoints: bool = False  # keep checkpoints/ after a completed run (a retention policy decides)
    resume_from: str | None = None  # an earlier output_dir: continue from its last checkpoint
    # lora
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: list[str] | None = None
    virtual_tokens: int = 20  # prompt and prefix tuning: learned positions before every text
    unfreeze_every: int = 0  # full: open one more block every N steps, from the last down (0 = all from the start)
    gradient_checkpointing: bool = False  # recompute activations in the backward pass: less memory, slower steps
    # data
    text_field: str | None = None
    validation_split: float = 0.1  # used when the dataset has no validation file
    sample_prompts: list[str] = field(default_factory=list)
    device: str = "auto"  # auto | cpu | cuda
    distributed: DistributedConfig = field(default_factory=DistributedConfig)  # DDP or FSDP through the HF Trainer


def objective_for(model_type: str | None, task_type: str | None = None) -> str:
    t = (model_type or "").lower()
    task = (task_type or "").lower()
    if t in MASKED_TYPES or task in {"masked", "mlm", "fill_mask"}:
        return "masked"
    return "causal"


def lora_targets(model: nn.Module) -> list[str]:
    """Attention/MLP projection names present in this model (works for GPT-2, LLaMA, BERT...)."""
    import torch.nn as nn

    linear_types: tuple[type[nn.Module], ...]
    try:
        from transformers.pytorch_utils import Conv1D

        linear_types = (nn.Linear, Conv1D)
    except ImportError:
        logger.debug("transformers has no Conv1D; LoRA targets only nn.Linear layers")
        linear_types = (nn.Linear,)
    preferred = ["c_attn", "q_proj", "k_proj", "v_proj", "o_proj", "query", "key", "value", "q_lin", "v_lin"]
    names = {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, linear_types)}
    found = [p for p in preferred if p in names]
    if found:
        return found
    # fall back to every linear layer except the output head
    return sorted(n for n in names if n not in {"lm_head", "classifier", "cls", "pooler"})[:8]


def param_count(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def _load_tokenizer(params: LMTrainingParams) -> tuple[PreTrainedTokenizerBase, str]:
    from transformers import AutoTokenizer

    source = (
        params.tokenizer_path
        or params.model_name
        or (DEFAULT_MASKED_MODEL if params.objective == "masked" else DEFAULT_CAUSAL_MODEL)
    )
    tok = AutoTokenizer.from_pretrained(source)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    if params.objective == "masked" and tok.mask_token is None:
        raise ValueError(f"Tokenizer {source!r} has no mask token; masked LM needs a WordPiece/BERT tokenizer")
    return tok, source


def check_strategy(params: LMTrainingParams) -> None:
    """Refuse settings that do not work together, before anything is loaded."""
    strategy = params.strategy
    spec = get_strategy(strategy)
    if strategy != "full" and params.unfreeze_every:
        raise ValueError(f"Step-by-step unfreezing is for full fine-tuning; {strategy} keeps the model frozen")
    if strategy in PROMPTS and params.objective != "causal":
        raise ValueError(f"{strategy} needs a model that writes text (GPT-style), not a masked one")
    if strategy == "prefix_tuning" and params.gradient_checkpointing:
        raise ValueError("Prefix tuning feeds learned keys and values to every layer, which gradient checkpointing drops")
    if params.init == "scratch" and strategy != "full":
        raise ValueError(f"{strategy} adapts a trained model; a model built from scratch needs the full strategy")
    if params.distributed.is_distributed and (params.unfreeze_every or spec.load_options):
        raise ValueError("Step-by-step unfreezing and QLoRA train in one process; turn distributed training off")


def _merged_into_full_precision(
    adapter: Path, params: LMTrainingParams, tok: PreTrainedTokenizerBase
) -> PreTrainedModel:
    """The base model in its own precision with the adapters added: merging into 4-bit weights would round them."""
    from peft import PeftModel

    base, _ = _build_model(params, tok)
    return cast("PreTrainedModel", PeftModel.from_pretrained(base, str(adapter)).merge_and_unload())


def _build_model(
    params: LMTrainingParams, tok: PreTrainedTokenizerBase, options: dict[str, Any] | None = None
) -> tuple[PreTrainedModel, str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, BertConfig, GPT2Config

    auto = AutoModelForMaskedLM if params.objective == "masked" else AutoModelForCausalLM
    if params.init == "scratch":
        vocab = len(tok)
        cfg: PretrainedConfig
        if params.objective == "masked":
            cfg = BertConfig(
                vocab_size=vocab,
                hidden_size=params.n_embd,
                num_hidden_layers=params.n_layer,
                num_attention_heads=params.n_head,
                intermediate_size=params.n_embd * 4,
                max_position_embeddings=max(512, params.max_length),
                pad_token_id=tok.pad_token_id,
            )
        else:
            cfg = GPT2Config(
                vocab_size=vocab,
                n_positions=max(256, params.max_length),
                n_embd=params.n_embd,
                n_layer=params.n_layer,
                n_head=params.n_head,
                bos_token_id=tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
            )
        torch.manual_seed(params.seed)
        from_config: Callable[..., PreTrainedModel] = auto.from_config  # untyped in transformers
        return from_config(cfg), "scratch"
    source = params.model_name or (DEFAULT_MASKED_MODEL if params.objective == "masked" else DEFAULT_CAUSAL_MODEL)
    refuse_prompt_model(source, "trained further")
    try:
        model = auto.from_pretrained(source, **(options or {}))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not load model {source!r} for {params.objective} LM: {exc}") from exc
    if len(tok) > cast(int, model.get_input_embeddings().num_embeddings):
        model.resize_token_embeddings(len(tok))
    return model, source


def _tokenized_dataset(
    texts: list[str], tok: PreTrainedTokenizerBase, max_length: int, objective: str
) -> tuple[Dataset, int]:
    """Concatenate texts and cut into fixed blocks (standard LM packing)."""
    from datasets import Dataset

    sep = [tok.eos_token_id] if (objective == "causal" and tok.eos_token_id is not None) else []
    ids: list[int] = []
    for t in texts:
        enc = tok(t, add_special_tokens=objective == "masked", truncation=False)["input_ids"]
        ids.extend(enc + sep)
    block = max_length
    n_blocks = len(ids) // block
    if n_blocks == 0 and ids:
        ids = ids + [tok.pad_token_id] * (block - len(ids))
        n_blocks = 1
    blocks = [ids[i * block : (i + 1) * block] for i in range(n_blocks)]
    return Dataset.from_dict({"input_ids": blocks, "attention_mask": [[1] * block for _ in blocks]}), len(ids)


def generate_samples(
    model: PreTrainedModel, tok: PreTrainedTokenizerBase, prompts: list[str], max_new_tokens: int = 40, most: int = 3
) -> list[dict[str, str]]:
    import torch

    out: list[dict[str, str]] = []
    set_eval: Callable[[], object] = model.eval  # untyped in transformers
    set_eval()
    # generate comes from GenerationMixin, which PreTrainedModel does not declare
    generate = cast(Callable[..., torch.Tensor], model.generate)
    for prompt in prompts[:most]:
        enc = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                top_p=0.9,
                temperature=0.8,
                repetition_penalty=1.3,
                no_repeat_ngram_size=3,
                pad_token_id=tok.pad_token_id,
            )
        out.append({"prompt": prompt, "output": cast(str, tok.decode(gen[0], skip_special_tokens=True))})
    return out


OPTIMIZERS = {"adamw": "adamw_torch", "sgd": "sgd", "adafactor": "adafactor"}
SCHEDULERS = {"linear": "linear", "cosine": "cosine", "constant": "constant_with_warmup"}


def load_corpus(dataset_path: str, text_field: str | None, validation_split: float) -> tuple[list[str], list[str]]:
    """(training texts, validation texts) of a run: the validation split, or the first ``validation_split`` of the
    training texts when the dataset has none (and enough texts). Evaluation reads it again for the leakage check."""
    train_texts = load_texts(dataset_path, split="train", field=text_field, min_chars=20)
    val_texts: list[str] = []
    if resolve_split(dataset_path, "validation"):
        val_texts = load_texts(dataset_path, split="validation", field=text_field, min_chars=20)
    if not val_texts and validation_split > 0 and len(train_texts) >= MIN_TEXTS_FOR_VALIDATION_SPLIT:
        n_val = max(1, int(len(train_texts) * validation_split))
        val_texts, train_texts = train_texts[:n_val], train_texts[n_val:]
    return train_texts, val_texts


def latest_checkpoint(output_dir: str | Path | None) -> Path | None:
    """The newest ``checkpoints/checkpoint-<step>`` folder of a training output, if any."""
    if not output_dir:
        return None
    found = [p for p in (Path(output_dir) / "checkpoints").glob("checkpoint-*") if p.name.split("-")[-1].isdigit()]
    return max(found, key=lambda p: int(p.name.split("-")[-1])) if found else None


def _precision(mode: str, use_cpu: bool) -> tuple[dict[str, Any], str | None]:
    """TrainingArguments flags for ``mode``, and a note when the device cannot use it."""
    if mode == "fp16":
        if use_cpu:
            return {}, "fp16 needs a GPU; trained in fp32"
        return {"fp16": True}, None
    if mode == "bf16":
        import torch

        if not use_cpu and not torch.cuda.is_bf16_supported():
            return {}, "this GPU does not support bf16; trained in fp32"
        return {"bf16": True}, None
    return {}, None


def check_distribution(params: LMTrainingParams) -> None:
    """Refuse the multi-process combinations the language-model trainer does not run."""
    cfg = params.distributed
    sharded = cfg.is_distributed and cfg.distributed_strategy == "fsdp"
    checkpoint = latest_checkpoint(params.resume_from) if params.resume_from else None
    # The HF Trainer writes an FSDP checkpoint in its own layout and reads it back only under FSDP (and the reverse).
    if checkpoint is not None and any(checkpoint.glob("pytorch_model_fsdp*")) != sharded:
        written = "with FSDP" if not sharded else "without FSDP"
        raise ValueError(f"{checkpoint} was written {written}: resume it with the strategy that wrote it")
    if not cfg.is_distributed:
        return
    if cfg.distributed_strategy == "deepspeed":
        if params.mixed_precision == "fp16":
            raise ValueError("DeepSpeed runs here use bf16 or fp32; fp16 needs DeepSpeed's own loss scaling (not built)")
        if params.extras.ema_decay:
            raise ValueError("The weight average (EMA) is not supported with DeepSpeed; use ddp, or turn EMA off")
    if cfg.distributed_strategy == "fsdp" and params.strategy != "full":
        raise ValueError("LoRA trains few weights, so sharding them gains nothing: use ddp for a LoRA run")
    if cfg.distributed_strategy == "fsdp" and params.extras.ema_decay:
        raise ValueError("EMA keeps a whole copy of the weights, which FSDP shards: use ddp, or turn EMA off")


def train_language_model(params: LMTrainingParams, hooks: RunHooks | None = None) -> dict[str, Any]:
    from backend.core.engines.ml.training import distributed

    if distributed.current() is None:
        check_distribution(params)  # first: what cannot be spread over processes says how to run it instead
        check_strategy(params)
    if params.distributed.is_distributed and distributed.current() is None:
        return distributed.launch(train_language_model, params, params.distributed, hooks or RunHooks())
    with determinism(params.extras.deterministic) as determinism_state:
        summary = _train_language_model(params, hooks)
    summary["determinism"] = determinism_state
    return summary


def _train_language_model(params: LMTrainingParams, hooks: RunHooks | None = None) -> dict[str, Any]:
    import torch
    from transformers import DataCollatorForLanguageModeling, Trainer, TrainerCallback, TrainingArguments, set_seed

    from backend.core.engines.ml.training import distributed

    run_hooks = hooks or RunHooks()
    # Inside a worker of ``distributed.launch``: the HF Trainer joins its process group (DDP, or FSDP below), shards
    # the batches across ranks and saves checkpoints from rank 0; only rank 0 writes the model and the summary.
    dctx = distributed.current()
    world = dctx.world_size if dctx else 1
    is_main = dctx is None or dctx.is_main
    sharded = dctx is not None and dctx.strategy == "fsdp"
    ds = dctx is not None and dctx.strategy == "deepspeed"
    for name, value, allowed in (("optimizer", params.optimizer, OPTIMIZER_NAMES), ("scheduler", params.scheduler, SCHEDULERS),
                                 ("mixed_precision", params.mixed_precision, ("no", "fp16", "bf16"))):
        if value not in allowed:
            raise ValueError(f"Unknown {name} {value!r}; use one of {', '.join(allowed)}")
    set_seed(params.seed)
    out_dir = Path(params.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_cpu = params.device == "cpu" or (params.device == "auto" and not torch.cuda.is_available())
    if dctx is not None:
        use_cpu = dctx.device.type == "cpu"

    strategy = get_strategy(params.strategy)
    run_hooks.report(2, "Loading dataset", {})
    train_texts, val_texts = load_corpus(params.dataset_path, params.text_field, params.validation_split)
    if not train_texts:
        raise ValueError(f"No training text in {params.dataset_path}")

    run_hooks.report(5, "Loading tokenizer and model", {})
    tok, tok_source = _load_tokenizer(params)
    model: nn.Module
    options = load_options(strategy, torch.device("cpu" if use_cpu else "cuda"))
    model, model_source = _build_model(params, tok, options)
    if options is not None:
        from peft import prepare_model_for_kbit_training

        prepare: Any = prepare_model_for_kbit_training  # peft leaves it untyped
        model = prepare(model, use_gradient_checkpointing=False)

    lora_info = None
    prompt_info = None
    if params.strategy in PROMPTS:
        model, prompt_info = with_prompt(
            cast("PreTrainedModel", model), params.strategy, params.virtual_tokens, params.max_length
        )
    elif strategy.low_rank:
        from peft import LoraConfig, TaskType, get_peft_model

        targets = params.lora_target_modules or lora_targets(model)
        task = TaskType.CAUSAL_LM if params.objective == "causal" else TaskType.FEATURE_EXTRACTION
        lcfg = LoraConfig(
            r=params.lora_r,
            lora_alpha=params.lora_alpha,
            lora_dropout=params.lora_dropout,
            target_modules=targets,
            task_type=task,
            fan_in_fan_out=any(t == "c_attn" for t in targets),
        )
        model = get_peft_model(cast("PreTrainedModel", model), lcfg)
        lora_info = {"target_modules": targets, "r": params.lora_r, "alpha": params.lora_alpha}
    counts = param_count(model)
    unfreezing = Unfreezing(model, params.unfreeze_every) if params.unfreeze_every else None

    run_hooks.report(8, f"Tokenizing {len(train_texts)} train / {len(val_texts)} validation texts", {})
    train_ds, train_tokens = _tokenized_dataset(train_texts, tok, params.max_length, params.objective)
    val_ds, _ = _tokenized_dataset(val_texts, tok, params.max_length, params.objective) if val_texts else (None, 0)
    collator = DataCollatorForLanguageModeling(tok, mlm=params.objective == "masked", mlm_probability=0.15)

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (params.batch_size * params.gradient_accumulation_steps * world)))
    planned = math.ceil(steps_per_epoch * params.num_epochs)
    max_steps = min(planned, params.max_steps) if params.max_steps and params.max_steps > 0 else planned
    eval_every = max(1, max_steps // 5)

    history: list[dict[str, Any]] = []
    run_state: dict[str, Any] = {"stopped": False, "paused_seconds": 0.0, "early_stopped": False, "target_met": False}
    best_eval: dict[str, float] = {"loss": math.inf, "since": 0}
    resume_checkpoint = latest_checkpoint(params.resume_from) if params.resume_from else None
    if params.resume_from and resume_checkpoint is None:
        raise ValueError(f"No checkpoint to resume from in {params.resume_from} (it keeps one only when stopped)")
    precision, precision_note = _precision(params.mixed_precision, use_cpu)
    ema: EMA | None = None

    class Live(TrainerCallback):
        def _wait_if_paused(self, control: Any) -> None:
            signal = run_hooks.control()
            if signal == "stopped":
                run_state["stopped"] = True
                control.should_training_stop = True
                control.should_save = True  # a checkpoint to resume from
                return
            if signal == "paused":
                t0 = time.time()
                run_hooks.report(None, "Training paused", {})
                while signal == "paused":
                    time.sleep(0.5)
                    signal = run_hooks.control()
                run_state["paused_seconds"] += time.time() - t0
                if signal == "stopped":
                    run_state["stopped"] = True
                    control.should_training_stop = True
                    control.should_save = True
                else:
                    run_hooks.report(None, "Training resumed", {})

        def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            # Here rather than before training: the optimizer only takes the weights that are open when it is built.
            if unfreezing is not None and unfreezing.at(state.global_step):
                run_hooks.report(None, f"Training {unfreezing.open} of {len(unfreezing.groups)} groups of layers", {})

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if ema is not None:
                ema.update(kwargs["model"])
            self._wait_if_paused(control)

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if ema is not None and is_main:
                torch.save(ema.state_dict(), Path(args.output_dir) / f"checkpoint-{state.global_step}" / EMA_FILE)
            run_hooks.checkpoint_saved()

        def on_evaluate(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            loss = (kwargs.get("metrics") or {}).get("eval_loss")
            if loss is not None and params.target_metric:
                seen = {"eval_loss": loss, "eval_perplexity": math.exp(min(20, loss))}
                if target_met(seen, params.target_metric, params.target_op, params.target_value):
                    run_state["target_met"] = True
                    control.should_training_stop = True
                    run_hooks.report(None, f"Target met: {params.target_metric} {params.target_op} {params.target_value}", {})
                    return
            if loss is None or not params.early_stopping_patience:
                return
            if loss < best_eval["loss"]:
                best_eval.update(loss=loss, since=0)
                return
            best_eval["since"] += 1
            if best_eval["since"] >= params.early_stopping_patience:
                run_state["early_stopped"] = True
                control.should_training_stop = True
                run_hooks.report(None, f"Early stopping: eval loss has not improved for {best_eval['since']} evaluations", {})

        def on_log(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            logs = dict(kwargs.get("logs") or {})
            entry = {"step": state.global_step, **{k: round(v, 4) if isinstance(v, float) else v for k, v in logs.items()}}
            if "eval_loss" in logs:
                entry["eval_perplexity"] = round(math.exp(min(20, logs["eval_loss"])), 2)
            history.append(entry)
            pct = 10 + 80 * state.global_step / max(1, state.max_steps)
            msg = f"Step {state.global_step}/{state.max_steps}"
            if "loss" in logs:
                msg += f" · loss {logs['loss']:.3f}"
            if "eval_loss" in logs:
                msg += f" · eval loss {logs['eval_loss']:.3f} (ppl {entry['eval_perplexity']})"
            run_hooks.report(pct, msg, {"step": state.global_step, "max_steps": state.max_steps, "last": entry})

    # Torch optimizers the HF Trainer does not name, or per-group learning rates, are built here; HF makes the schedule.
    custom_optimizer = None
    hf_optim = OPTIMIZERS.get(params.optimizer)
    if hf_optim is None or (params.extras.lr_multipliers and params.optimizer != "adafactor"):
        custom_optimizer = build_optimizer(
            params.optimizer, model, params.learning_rate, params.weight_decay, True, params.extras.lr_multipliers
        )
    elif params.extras.lr_multipliers:
        raise ValueError("lr_multipliers is not available with adafactor; pick another optimizer")
    # FSDP2 through accelerate: one shard unit per transformer block (the model's ``_no_split_modules``); checkpoints
    # and the final model are gathered whole, so they load on any number of processes.
    fsdp: dict[str, Any] = (
        {"fsdp": "full_shard auto_wrap", "fsdp_config": {"version": 2, "state_dict_type": "FULL_STATE_DICT"}}
        if sharded else {}
    )
    zero: dict[str, Any] = {}
    if ds:
        distributed.require_deepspeed()
        zero["deepspeed"] = distributed.deepspeed_config(
            params.distributed.zero_stage, params.batch_size, params.gradient_accumulation_steps, params.grad_clip
        )
    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=params.batch_size,
        per_device_eval_batch_size=params.batch_size,
        gradient_accumulation_steps=params.gradient_accumulation_steps,
        learning_rate=params.learning_rate,
        weight_decay=params.weight_decay,
        optim=hf_optim or OPTIMIZERS["adamw"],
        lr_scheduler_type=SCHEDULERS[params.scheduler],
        max_grad_norm=params.grad_clip,
        warmup_steps=int(max_steps * params.warmup_ratio),
        num_train_epochs=params.num_epochs,
        max_steps=max_steps,
        logging_steps=max(1, min(10, max_steps // 20 or 1)),
        eval_strategy="steps" if val_ds is not None else "no",
        eval_steps=eval_every,
        save_strategy="steps",
        save_steps=params.checkpoint_steps or max_steps + 1,  # otherwise only on stop (should_save)
        save_total_limit=params.save_total_limit,
        gradient_checkpointing=params.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},  # also works when the embeddings are frozen
        **precision,
        report_to=[],
        use_cpu=use_cpu,
        seed=params.seed,
        dataloader_num_workers=0,
        disable_tqdm=True,
        **fsdp,
        **zero,
    )
    ema = make_ema(model, params.extras.ema_decay)
    if ema is not None and resume_checkpoint is not None and (resume_checkpoint / EMA_FILE).is_file():
        ema.load_state_dict(torch.load(resume_checkpoint / EMA_FILE, map_location="cpu", weights_only=True))
    trainer = Trainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, data_collator=collator, callbacks=[Live()],
        optimizers=(custom_optimizer, None),
    )

    run_hooks.report(
        10,
        f"Training {model_source} ({counts['trainable']:,} trainable of {counts['total']:,} "
        f"params) for {max_steps} steps on {'CPU' if use_cpu else 'GPU'}",
        {},
    )
    started = time.time()
    train_out = trainer.train(resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None)
    train_seconds = time.time() - started - run_state["paused_seconds"]
    if ema is not None:  # evaluation and the saved model use the averaged weights
        cast("nn.Module", trainer.model).load_state_dict(ema.shadow)

    metrics: dict[str, Any] = {
        "train_loss": round(train_out.training_loss, 4),
        "steps": trainer.state.global_step,
        "train_seconds": round(train_seconds, 1),
        "train_tokens": train_tokens,
    }
    if val_ds is not None:
        run_hooks.report(92, "Evaluating on the validation split", {})
        ev = trainer.evaluate()
        metrics["eval_loss"] = round(ev["eval_loss"], 4)
        metrics["eval_perplexity"] = round(math.exp(min(20, ev["eval_loss"])), 2)

    run_hooks.report(95, "Saving model", {})
    if sharded:  # every rank takes part in gathering the shards; rank 0 writes them
        trainer.save_model(str(out_dir))
    if ds:  # the engine holds the trained weights; the model under it is whole (ZeRO 1 and 2)
        trainer.model = trainer.accelerator.unwrap_model(trainer.model)
    if not is_main:
        return {}
    if sharded:
        model = cast("PreTrainedModel", type(trainer.accelerator.unwrap_model(trainer.model)).from_pretrained(str(out_dir)))
    elif lora_info is not None:
        peft_model = cast("PeftModel", trainer.model)
        adapter_dir = out_dir / "lora_adapter"
        peft_model.save_pretrained(str(adapter_dir))
        if strategy.load_options:
            model = _merged_into_full_precision(adapter_dir, params, tok)
        else:
            model = cast("PreTrainedModel", peft_model.merge_and_unload())
        lora_info["adapter_path"] = str(adapter_dir)
    else:
        model = cast("PreTrainedModel", trainer.model)
    if prompt_info is not None:
        save_prompt_model(cast(PromptedLM, trainer.model), out_dir)
    else:
        model.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))

    samples: list[dict[str, str]] = []
    if params.objective == "causal":
        prompts = params.sample_prompts or [" ".join(train_texts[0].split()[:6])]
        try:
            samples = generate_samples(model, tok, prompts)
        except (RuntimeError, ValueError, TypeError, IndexError) as exc:  # generation is a nice-to-have
            logger.warning("Sample generation failed: %s", exc)
            samples = [{"prompt": prompts[0], "output": f"(generation failed: {exc})"}]

    summary = {
        "model_path": str(out_dir),
        "output_path": str(out_dir),
        "objective": params.objective,
        "init": params.init,
        "base_model": model_source,
        "tokenizer": tok_source,
        "strategy": params.strategy,
        "lora": lora_info,
        "prompt": prompt_info,
        "unfrozen_groups": unfreezing.open if unfreezing else None,
        "gradient_checkpointing": params.gradient_checkpointing,
        "parameters": counts,
        "metrics": metrics,
        "stopped_early": run_state["stopped"],
        "early_stopped": run_state["early_stopped"],
        "target_met": run_state["target_met"],
        "stop_reason": stop_reason(
            stopped=run_state["stopped"], target_hit=run_state["target_met"],
            early_stopped=run_state["early_stopped"], has_target=bool(params.target_metric),
        ),
        "resumed_from": str(resume_checkpoint) if resume_checkpoint else None,
        "checkpoint": str(latest_checkpoint(out_dir)) if run_state["stopped"] and latest_checkpoint(out_dir) else None,
        "precision": params.mixed_precision if not precision_note else "no",
        "optimizer": params.optimizer,
        "ema_decay": params.extras.ema_decay,
        **({"distributed": distributed.summary(params.distributed)} if dctx else {}),
        **({"precision_note": precision_note} if precision_note else {}),
        "history": history[-200:],
        "samples": samples,
        "params": {
            **{k: v for k, v in asdict(params).items() if k not in ("sample_prompts", "distributed")},
            "extras": params.extras.model_dump(),  # asdict leaves a pydantic model as it is, which is not JSON
        },
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    import shutil

    # A stopped run keeps its checkpoint so it can be resumed; with a retention policy the caller prunes instead.
    if not run_state["stopped"] and not params.keep_checkpoints:
        shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)
    return summary
