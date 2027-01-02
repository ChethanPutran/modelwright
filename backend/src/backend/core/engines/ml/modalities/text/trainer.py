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

It trains on the generic loop (``lm_program``). Progress, pause and stop go through a `RunHooks` object so the
caller (the pipeline handler) can report live metrics and honour user controls.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.runtime.prompt_runtime import refuse_prompt_model
from backend.core.engines.ml.runtime.records import resolve_split
from backend.core.engines.ml.training.options import OPTIMIZER_NAMES, DistributedConfig, OptimExtras

from .adapters import PROMPTS, get_strategy
from .corpus import Texts
from .lm_checkpoint import check_layout
from .lm_checkpoint import latest_checkpoint as latest_checkpoint
from .token_blocks import TokenBlocks, pack

if TYPE_CHECKING:
    import torch.nn as nn
    from transformers import PretrainedConfig, PreTrainedModel, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

CAUSAL_TYPES = {"gpt", "gpt2", "causal", "llama", "opt", "generation", "clm"}
MASKED_TYPES = {"bert", "roberta", "distilbert", "masked", "mlm", "encoder"}
DEFAULT_CAUSAL_MODEL = "distilgpt2"
DEFAULT_MASKED_MODEL = "distilbert-base-uncased"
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
    distributed: DistributedConfig = field(default_factory=DistributedConfig)  # DDP, FSDP or DeepSpeed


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
    texts: Iterable[str],
    tok: PreTrainedTokenizerBase,
    max_length: int,
    objective: str,
    scratch: str | Path | None = None,
) -> tuple[TokenBlocks, int]:
    """Concatenate texts and cut into fixed blocks (standard LM packing), the ids kept in a file under ``scratch``."""
    sep = [tok.eos_token_id] if (objective == "causal" and tok.eos_token_id is not None) else []

    def encode(batch: list[str]) -> list[list[int]]:
        encoded = tok(batch, add_special_tokens=objective == "masked", truncation=False)
        return cast("list[list[int]]", encoded["input_ids"])

    with tempfile.TemporaryFile(dir=scratch) as ids:  # unnamed: gone with the process, however it ends
        return pack(texts, encode, cast("list[int]", sep), max_length, cast(int, tok.pad_token_id), ids)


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


SCHEDULERS = ("linear", "cosine", "constant")


def corpus(dataset_path: str, text_field: str | None, validation_split: float) -> tuple[Texts, Texts]:
    """(training texts, validation texts) of a run: the validation split, or the first ``validation_split`` of the
    training texts when the dataset has none (and enough texts). Neither is held in memory."""
    train = Texts(dataset_path, "train", text_field, min_chars=20)
    if resolve_split(dataset_path, "validation"):
        val = Texts(dataset_path, "validation", text_field, min_chars=20)
        if len(val):
            return train, val
    if validation_split > 0 and len(train) >= MIN_TEXTS_FOR_VALIDATION_SPLIT:
        n_val = max(1, int(len(train) * validation_split))
        return train.part(n_val), train.part(0, n_val)
    return train, train.part(0, 0)


def load_corpus(dataset_path: str, text_field: str | None, validation_split: float) -> tuple[list[str], list[str]]:
    """``corpus`` as lists, for the leakage check of an evaluation."""
    train, val = corpus(dataset_path, text_field, validation_split)
    return list(iter(train)), list(iter(val))


def check_distribution(params: LMTrainingParams) -> None:
    """Refuse the multi-process combinations the language-model trainer does not run."""
    cfg = params.distributed
    checkpoint = latest_checkpoint(params.resume_from) if params.resume_from else None
    if checkpoint is not None:
        check_layout(checkpoint, cfg.distributed_strategy if cfg.is_distributed else "none")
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
    from backend.core.engines.ml.training import distributed, parallel

    if distributed.current() is None:
        check_distribution(params)  # first: what cannot be spread over processes says how to run it instead
        check_strategy(params)
    return parallel.start(_train_language_model, params, params.distributed, hooks or RunHooks())


def _train_language_model(params: LMTrainingParams, hooks: RunHooks) -> dict[str, Any]:
    """One process. Module-level so spawned ranks can import it."""
    from . import lm_program

    for name, value, allowed in (
        ("optimizer", params.optimizer, OPTIMIZER_NAMES),
        ("scheduler", params.scheduler, SCHEDULERS),
        ("mixed_precision", params.mixed_precision, ("no", "fp16", "bf16")),
    ):
        if value not in allowed:
            raise ValueError(f"Unknown {name} {value!r}; use one of {', '.join(allowed)}")
    return lm_program.train(params, hooks)
