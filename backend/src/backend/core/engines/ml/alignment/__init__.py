"""Preference and reinforcement learning on language models: DPO, IPO, SimPO, ORPO, KTO, reward models, PPO, GRPO, Dr. GRPO, GSPO and RLOO.

The Fine-tuning stage runs it when its ``method`` is not "sft". ``config`` lists the methods, ``losses`` holds the
objectives, ``preference`` trains on compared answers and ``rollout`` on answers the model samples itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from backend.core.engines.ml.alignment.config import METHODS, AlignmentSettings

if TYPE_CHECKING:
    from backend.core.engines.ml.alignment.models import AlignmentParams
    from backend.core.engines.ml.runtime.hooks import RunHooks


def train_alignment(params: AlignmentParams, hooks: RunHooks | None = None) -> dict[str, Any]:
    """Train with the method the settings name; blocking, so callers run it off the event loop."""
    from backend.core.engines.ml.alignment.preference import train_preference
    from backend.core.engines.ml.alignment.rollout import train_rollout
    from backend.core.engines.ml.runtime.hooks import RunHooks as Hooks

    family = METHODS[params.settings.method].family
    if family == "sft":
        raise ValueError("SFT learns from example texts: use the language-model trainer")
    return (train_preference if family == "preference" else train_rollout)(params, hooks or Hooks())


__all__ = ["METHODS", "AlignmentSettings", "train_alignment"]
