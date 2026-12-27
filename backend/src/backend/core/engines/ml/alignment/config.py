"""Settings of preference and reinforcement learning on a language model: the single source of their defaults and limits.

``FinetuningConfig`` inherits ``AlignmentSettings``, so the Fine-tuning stage has them; ``method`` "sft" ignores them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

Method = Literal["sft", "dpo", "ipo", "simpo", "orpo", "kto", "reward_model", "ppo", "grpo", "dr_grpo", "gspo", "rloo"]
RewardSource = Literal["answer_match", "reward_model", "ai_judge"]
Family = Literal["sft", "preference", "rollout"]
DEFAULT_JUDGE = "Qwen/Qwen3-0.6B"


@dataclass(frozen=True)
class MethodSpec:
    """What the form and the trainers need to know of a method."""

    label: str
    family: Family
    needs_reference: bool = False  # compares with the model as it was before training
    strength: float = 0.0  # what ``method_beta`` 0 stands for: beta of a preference loss, the KL weight of a rollout


METHODS: dict[str, MethodSpec] = {
    "sft": MethodSpec("SFT: learn from example texts", "sft"),
    "dpo": MethodSpec("DPO: prefer the chosen answer", "preference", True, 0.1),
    "ipo": MethodSpec("IPO: DPO with a bounded preference margin", "preference", True, 0.1),
    "simpo": MethodSpec("SimPO: preference without a reference model", "preference", False, 2.0),
    "orpo": MethodSpec("ORPO: supervised and preference loss in one", "preference", False, 0.1),
    "kto": MethodSpec("KTO: learn from good and bad answers, no pairs needed", "preference", True, 0.1),
    "reward_model": MethodSpec("Reward model: score answers (for PPO and GRPO)", "preference"),
    "ppo": MethodSpec("PPO: maximise a reward (RLHF)", "rollout", True, 0.05),
    "grpo": MethodSpec("GRPO: compare a group of sampled answers", "rollout", True, 0.04),
    "dr_grpo": MethodSpec("Dr. GRPO: GRPO without its length and spread bias", "rollout", True, 0.0),
    "gspo": MethodSpec("GSPO: GRPO with whole-answer ratios", "rollout", True, 0.0),
    "rloo": MethodSpec("RLOO: REINFORCE with a leave-one-out baseline", "rollout", True, 0.03),
}

REWARD_SOURCES: dict[str, str] = {
    "answer_match": "The dataset's answer (verifiable reward)",
    "reward_model": "A trained reward model (RLHF)",
    "ai_judge": "A language model as judge (RLAIF)",
}


def methods_of(family: Family) -> list[str]:
    return [name for name, spec in METHODS.items() if spec.family == family]


class AlignmentSettings(BaseModel):
    method: Method = Field(default="sft", description="How the model learns from the dataset")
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


__all__ = [
    "DEFAULT_JUDGE",
    "METHODS",
    "REWARD_SOURCES",
    "AlignmentSettings",
    "Method",
    "MethodSpec",
    "RewardSource",
    "methods_of",
]
