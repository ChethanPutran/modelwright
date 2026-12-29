"""The fine-tuning methods the plugin adds, in the order the form lists them."""

from __future__ import annotations

from typing import Any

from backend.core.engines.ml.training.finetuning_methods import FinetuningMethod


def _preference(method_id: str, label: str, **spec: Any) -> FinetuningMethod:
    return FinetuningMethod(method_id, label, "preference", "modelwright_llm.preference:train_preference", **spec)


def _sampled(method_id: str, label: str, **spec: Any) -> FinetuningMethod:
    return FinetuningMethod(method_id, label, "rollout", "modelwright_llm.rollout:train_rollout", **spec)


METHODS = (
    _preference("dpo", "DPO: prefer the chosen answer", needs_reference=True, strength=0.1),
    _preference("ipo", "IPO: DPO with a bounded preference margin", needs_reference=True, strength=0.1),
    _preference("simpo", "SimPO: preference without a reference model", strength=2.0),
    _preference("orpo", "ORPO: supervised and preference loss in one", strength=0.1),
    _preference("kto", "KTO: learn from good and bad answers, no pairs needed", needs_reference=True, strength=0.1),
    _preference("reward_model", "Reward model: score answers (for PPO and GRPO)"),
    _sampled("ppo", "PPO: maximise a reward (RLHF)", needs_reference=True, strength=0.05),
    _sampled("grpo", "GRPO: compare a group of sampled answers", needs_reference=True, strength=0.04),
    _sampled("dr_grpo", "Dr. GRPO: GRPO without its length and spread bias", needs_reference=True),
    _sampled("gspo", "GSPO: GRPO with whole-answer ratios", needs_reference=True),
    _sampled("rloo", "RLOO: REINFORCE with a leave-one-out baseline", needs_reference=True, strength=0.03),
)
