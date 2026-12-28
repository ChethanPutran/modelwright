"""Loads, wraps and saves the models preference training uses, and paces the training loop.

The policy stays in evaluation mode while it learns: dropout would make the same answer's probability differ between
two passes, and every method here compares such probabilities.
"""

from __future__ import annotations

import copy
import inspect
import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from backend.core.engines.ml.alignment.config import METHODS, AlignmentSettings
from backend.core.engines.ml.modalities.text.adapters import refuse_prompt_model
from backend.core.engines.ml.modalities.text.trainer import DEFAULT_CAUSAL_MODEL, lora_targets, param_count
from backend.core.engines.ml.runtime.hooks import RunHooks

if TYPE_CHECKING:
    import torch
    import torch.nn as nn
    from transformers import PreTrainedTokenizerBase

PAUSE_POLL_SECONDS = 0.5
HISTORY_KEPT = 200
REWARD_FILE = "reward_model.json"  # marks a folder as a reward model


@dataclass
class AlignmentParams:
    """One preference-training run."""

    dataset_path: str
    output_dir: str
    settings: AlignmentSettings
    model_name: str = DEFAULT_CAUSAL_MODEL
    strategy: str = "lora"  # lora | full
    learning_rate: float = 1e-4
    num_epochs: float = 1.0
    max_steps: int = 100  # 0 = no cap (epochs decide)
    batch_size: int = 4
    max_length: int = 128
    grad_clip: float = 1.0
    seed: int = 42
    validation_split: float = 0.1
    lora_r: int = 8
    lora_alpha: int = 16
    lora_target_modules: list[str] | None = None
    device: str = "auto"  # auto | cpu | cuda
    sample_prompts: list[str] = field(default_factory=list)

    @property
    def strength(self) -> float:
        """``method_beta``, or the method's usual value when it is 0."""
        return self.settings.method_beta or METHODS[self.settings.method].strength


def device_of(name: str) -> torch.device:
    import torch

    return torch.device("cuda" if name != "cpu" and torch.cuda.is_available() else "cpu")


def load_tokenizer(source: str) -> PreTrainedTokenizerBase:
    from transformers import AutoTokenizer

    try:
        tok = cast("PreTrainedTokenizerBase", AutoTokenizer.from_pretrained(source))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not load the tokenizer of {source!r}: {exc}") from exc
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    if tok.pad_token_id is None:
        raise ValueError(f"The tokenizer of {source!r} has no padding, end or unknown token to pad with")
    return tok


def load_model(source: str, device: torch.device, *, reward: bool = False, full_precision: bool = False) -> nn.Module:
    """A causal language model, or with ``reward`` a model with one score per text."""
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification

    refuse_prompt_model(source, "trained further")
    try:
        model = cast(
            "nn.Module",
            AutoModelForSequenceClassification.from_pretrained(source, num_labels=1)
            if reward
            else AutoModelForCausalLM.from_pretrained(source),
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not load {source!r} as a {'reward' if reward else 'language'} model: {exc}") from exc
    if full_precision or device.type == "cpu":  # half precision is slow on a CPU and too coarse to update
        model = model.float()
    return model.to(device).eval()


def with_lora(model: nn.Module, params: AlignmentParams, *, reward: bool = False) -> tuple[nn.Module, dict[str, Any]]:
    from peft import LoraConfig, TaskType, get_peft_model

    targets = params.lora_target_modules or lora_targets(model)
    config = LoraConfig(
        r=params.lora_r,
        lora_alpha=params.lora_alpha,
        lora_dropout=0.0,
        target_modules=targets,
        task_type=TaskType.SEQ_CLS if reward else TaskType.CAUSAL_LM,
        fan_in_fan_out="c_attn" in targets,
    )
    wrapped = cast("nn.Module", get_peft_model(cast(Any, model), config))
    return wrapped.eval(), {"target_modules": targets, "r": params.lora_r, "alpha": params.lora_alpha}


class Reference:
    """The policy as it was before training: LoRA's base model, else a frozen copy."""

    def __init__(self, policy: nn.Module, lora: bool) -> None:
        self.policy = policy
        self.copy = None if lora else copy.deepcopy(policy).requires_grad_(False)

    @contextmanager
    def model(self) -> Iterator[nn.Module]:
        if self.copy is not None:
            yield self.copy
            return
        with cast(Any, self.policy).disable_adapter():
            yield self.policy


def _base_forward(model: nn.Module) -> Callable[..., Any]:
    get_base = getattr(model, "get_base_model", None)
    return cast(Callable[..., Any], (get_base() if callable(get_base) else model).forward)


def forward(model: nn.Module, ids: torch.Tensor, attention: torch.Tensor, **extra: Any) -> Any:
    """One pass; positions count the real tokens, so padding on either side changes nothing."""
    if "position_ids" in inspect.signature(_base_forward(model)).parameters:
        extra["position_ids"] = (attention.cumsum(-1) - 1).clamp(min=0)
    return model(input_ids=ids, attention_mask=attention, **extra)


def save_model(model: nn.Module, tok: PreTrainedTokenizerBase, out_dir: Path, lora: dict[str, Any] | None) -> nn.Module:
    """Write the model (its adapters merged, and kept beside it); returns what was saved."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wrapped = cast(Any, model)
    if lora is not None:
        adapter = out_dir / "lora_adapter"
        wrapped.save_pretrained(str(adapter))
        lora["adapter_path"] = str(adapter)
        wrapped = wrapped.merge_and_unload()
    wrapped.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))
    return cast("nn.Module", wrapped)


class Pace:
    """Reports each step and makes the loop wait while paused and end when stopped."""

    def __init__(self, hooks: RunHooks, max_steps: int) -> None:
        self.hooks, self.max_steps = hooks, max_steps
        self.stopped = False
        self.history: list[dict[str, Any]] = []
        self.paused_seconds = 0.0

    def go_on(self) -> bool:
        """False once the user stopped the step; blocks while it is paused."""
        signal = self.hooks.control()
        if signal == "paused":
            began = time.monotonic()
            self.hooks.report(None, "Training paused", {})
            while signal == "paused":
                time.sleep(PAUSE_POLL_SECONDS)
                signal = self.hooks.control()
            self.paused_seconds += time.monotonic() - began
            if signal != "stopped":
                self.hooks.report(None, "Training resumed", {})
        self.stopped = self.stopped or signal == "stopped"
        return not self.stopped

    def step(self, step: int, **values: float) -> None:
        entry: dict[str, Any] = {"step": step, **{k: round(v, 4) for k, v in values.items()}}
        self.history.append(entry)
        shown = " · ".join(f"{k.replace('_', ' ')} {v:.3f}" for k, v in values.items())
        self.hooks.report(
            10 + 80 * step / max(1, self.max_steps),
            f"Step {step}/{self.max_steps} · {shown}",
            {"step": step, "max_steps": self.max_steps, "last": entry},
        )


def planned_steps(examples: int, params: AlignmentParams) -> int:
    planned = max(1, round(-(-examples // params.batch_size) * params.num_epochs))
    return min(planned, params.max_steps) if params.max_steps > 0 else planned


def batches(count: int, batch_size: int, steps: int, seed: int) -> Iterator[list[int]]:
    """``steps`` batches of row numbers, a new order each pass over the data."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    order: list[int] = []
    for _ in range(steps):
        if not order:
            order = torch.randperm(count, generator=generator).tolist()
        yield order[:batch_size]
        order = order[batch_size:]


def summary(
    params: AlignmentParams,
    pace: Pace,
    counts: dict[str, int],
    lora: dict[str, Any] | None,
    metrics: dict[str, Any],
    **extra: Any,
) -> dict[str, Any]:
    """The step's result, in the shape the text trainer returns; also written next to the model."""
    out: dict[str, Any] = {
        "output_path": params.output_dir,
        "objective": params.settings.method,
        "method": params.settings.method,
        "base_model": params.model_name,
        "strategy": params.strategy,
        "lora": lora,
        "parameters": counts,
        "metrics": metrics,
        "stopped_early": pace.stopped,
        "history": pace.history[-HISTORY_KEPT:],
        "params": {k: v for k, v in asdict(params).items() if k not in ("settings", "sample_prompts")}
        | params.settings.model_dump(include=set(AlignmentSettings.model_fields)),
        **extra,
    }
    path = Path(params.output_dir) / "training_summary.json"
    path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return out


__all__ = [
    "REWARD_FILE",
    "AlignmentParams",
    "Pace",
    "Reference",
    "batches",
    "device_of",
    "forward",
    "load_model",
    "load_tokenizer",
    "param_count",
    "planned_steps",
    "save_model",
    "summary",
    "with_lora",
]
