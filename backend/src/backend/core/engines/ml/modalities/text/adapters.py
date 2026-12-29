"""Ways to fine-tune a language model while changing few of its weights, or none.

``lora``    low-rank layers beside the attention projections, merged into the model before it is saved
``prompt_tuning``, ``prefix_tuning``   learned positions in front of every text (``runtime/prompt_runtime.py``)

Plugins add strategies (``register_finetuning_strategy``): QLoRA, LoRA on a base model held in 4 bits, is in
``modelwright-llm``.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Any

from backend.core.engines.ml.registry import Registry
from backend.core.engines.ml.runtime.prompt_runtime import KINDS, PromptedLM
from backend.core.platform.first_party import install_hint, provider

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel

PROMPTS = KINDS


@dataclass(frozen=True)
class Strategy:
    """What of the model trains."""

    id: str
    label: str
    low_rank: bool = False  # trains LoRA adapters, which are merged before the model is saved
    # "package.module:function" (device -> ``from_pretrained`` arguments) of a base model held in fewer bits; the
    # adapters are then merged into the base in its own precision.
    load_options: str = ""


STRATEGIES: Registry[Strategy] = Registry("fine-tuning strategy")
for _strategy in (
    Strategy("lora", "LoRA (small adapters, merged on save)", low_rank=True),
    Strategy("full", "Full fine-tune"),
    Strategy("prompt_tuning", "Prompt tuning (learned words before every text)"),
    Strategy("prefix_tuning", "Prefix tuning (learned context in every layer)"),
):
    STRATEGIES.register(_strategy.id, _strategy)


def get_strategy(name: str) -> Strategy:
    """The strategy; ValueError naming the first-party plugin that brings it when it is not here."""
    if name in STRATEGIES:
        return STRATEGIES.get(name)
    plugin = provider("finetuning_strategy", name)
    if plugin is not None:
        raise ValueError(f"To train with {plugin.provides['finetuning_strategy'][name]!r}, {install_hint(plugin)}")
    raise ValueError(f"Fine-tuning strategy {name!r} is not supported; use one of {', '.join(STRATEGIES)}")


def load_options(strategy: Strategy, device: torch.device) -> dict[str, Any] | None:
    """The ``from_pretrained`` arguments of a strategy that holds the base model in fewer bits, else None."""
    if not strategy.load_options:
        return None
    module, _, function = strategy.load_options.partition(":")
    options: dict[str, Any] = getattr(import_module(module), function)(device)
    return options


def with_prompt(
    model: PreTrainedModel, strategy: str, tokens: int, max_length: int
) -> tuple[PromptedLM, dict[str, Any]]:
    """``model`` with ``tokens`` learned positions in front of every text; only they train."""
    room = getattr(model.config, "max_position_embeddings", None)
    if room and max_length + tokens > room:
        raise ValueError(
            f"{max_length} tokens per block and {tokens} learned ones do not fit the {room} positions of this model: "
            f"lower the block length to {room - tokens} or less"
        )
    return PromptedLM(model, strategy, tokens), {"kind": strategy, "tokens": tokens}
