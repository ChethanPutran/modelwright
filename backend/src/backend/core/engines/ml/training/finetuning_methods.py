"""The Fine-tuning stage's methods: how a language model learns from the dataset.

``sft`` (learn from example texts) is built in and runs on the language-model trainer. Plugins register the others
(``register_finetuning_method``): the preference and reward methods are in ``modelwright-llm``. The settings those share
are here, because the stage's config, and so every saved pipeline, holds them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import import_module
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from backend.core.engines.ml.registry import Registry
from backend.core.platform.first_party import install_hint, provider

if TYPE_CHECKING:
    from backend.core.engines.ml.runtime.hooks import RunHooks

SFT = "sft"
RewardSource = Literal["answer_match", "reward_model", "ai_judge"]
Family = Literal["sft", "preference", "rollout"]
DEFAULT_JUDGE = "Qwen/Qwen3-0.6B"


@dataclass(frozen=True)
class FinetuningMethod:
    """What the form and the stage need to know of a method."""

    id: str
    label: str
    family: Family  # "preference" learns from compared answers, "rollout" from answers the model samples itself
    trainer: str = ""  # "package.module:function" (AlignmentParams, RunHooks) -> result, imported when a step runs it
    needs_reference: bool = False  # compares with the model as it was before training
    strength: float = 0.0  # what ``method_beta`` 0 stands for: beta of a preference loss, the KL weight of a rollout


METHODS: Registry[FinetuningMethod] = Registry("fine-tuning method")
METHODS.register(SFT, FinetuningMethod(SFT, "SFT: learn from example texts", "sft"))

REWARD_SOURCES: dict[str, str] = {
    "answer_match": "The dataset's answer (verifiable reward)",
    "reward_model": "A trained reward model (RLHF)",
    "ai_judge": "A language model as judge (RLAIF)",
}


def methods_of(family: Family) -> list[str]:
    return [name for name in METHODS if METHODS.get(name).family == family]


def get_method(name: str) -> FinetuningMethod:
    """The method; ValueError naming the first-party plugin that brings it when it is not here."""
    if name in METHODS:
        return METHODS.get(name)
    plugin = provider("finetuning_method", name)
    if plugin is not None:
        raise ValueError(f"To fine-tune with {plugin.provides['finetuning_method'][name]!r}, {install_hint(plugin)}")
    raise ValueError(f"Fine-tuning method {name!r} is not supported; use one of {', '.join(METHODS)}")


class AlignmentSettings(BaseModel):
    method: str = Field(default="sft", description="How the model learns from the dataset")
    method_beta: float = Field(
        default=0.0,
        ge=0,
        le=10,
        description="Preference strength (beta), or for sampled answers the weight that keeps the model near its start; "
        "0 = the method's usual value",
    )
    simpo_margin: float = Field(
        default=0.5, ge=0, le=20, description="SimPO: how much better the chosen answer should score"
    )
    reward_source: RewardSource = Field(
        default="answer_match", description="Where a sampled answer's reward comes from"
    )
    reward_model: str | None = Field(
        default=None, description="Reward model folder; empty = the reward step before this"
    )
    judge_model: str = Field(default=DEFAULT_JUDGE, description="Hugging Face model or folder that judges the answers")
    judge_criteria: str = Field(
        default="helpful, correct and harmless", min_length=1, max_length=500, description="What the judge looks for"
    )
    num_generations: int = Field(default=4, ge=1, le=64, description="Answers sampled for each prompt")
    max_new_tokens: int = Field(default=64, ge=1, le=2048, description="Longest sampled answer, in tokens")
    temperature: float = Field(default=1.0, gt=0, le=5, description="Sampling temperature")
    update_epochs: int = Field(default=1, ge=1, le=16, description="Passes over each batch of sampled answers")
    clip_range: float = Field(default=0.2, gt=0, le=1, description="How far one update may move the model")
    value_coef: float = Field(default=0.5, ge=0, le=10, description="PPO: weight of the value head's loss")


@dataclass
class AlignmentParams:
    """One preference-training run."""

    dataset_path: str
    output_dir: str
    settings: AlignmentSettings
    model_name: str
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
        return self.settings.method_beta or METHODS.get(self.settings.method).strength


def train_with_method(params: AlignmentParams, hooks: RunHooks | None = None) -> dict[str, Any]:
    """Train with the method the settings name; blocking, so callers run it off the event loop."""
    from backend.core.engines.ml.runtime.hooks import RunHooks as Hooks

    method = get_method(params.settings.method)
    if not method.trainer:
        raise ValueError("SFT learns from example texts: use the language-model trainer")
    module, _, function = method.trainer.partition(":")
    trainer: Callable[..., dict[str, Any]] = getattr(import_module(module), function)
    return trainer(params, hooks or Hooks())


__all__ = [
    "DEFAULT_JUDGE",
    "METHODS",
    "REWARD_SOURCES",
    "SFT",
    "AlignmentParams",
    "AlignmentSettings",
    "FinetuningMethod",
    "RewardSource",
    "get_method",
    "methods_of",
    "train_with_method",
]
