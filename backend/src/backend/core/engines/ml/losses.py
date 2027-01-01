"""The losses and metrics the platform brings as components. Each reads the model's ``scores`` and the ``target``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.core.engines.ml.components import Part
from backend.core.engines.ml.runtime.values import ARRAY, CLASSES, IDS, ValueType

IGNORED = -100


class CrossEntropy(Part):
    """Class scores against class ids; ids of -100 (and padding) do not count."""

    takes: Mapping[str, ValueType] = {"scores": ValueType(ARRAY), "target": ValueType(IDS)}

    def __call__(self, scores: Any, target: Any, target_mask: Any = None) -> Any:
        from torch.nn import functional

        if target_mask is not None:
            target = target.masked_fill(~target_mask, IGNORED)
        return functional.cross_entropy(scores.reshape(-1, scores.shape[-1]), target.reshape(-1), ignore_index=IGNORED)


class MeanSquaredError(Part):
    takes: Mapping[str, ValueType] = {"scores": ValueType(ARRAY), "target": ValueType(ARRAY)}

    def __call__(self, scores: Any, target: Any, target_mask: Any = None) -> Any:
        from torch.nn import functional

        scores = scores.reshape(target.shape)
        if target_mask is not None:
            scores, target = scores[target_mask], target[target_mask]
        return functional.mse_loss(scores, target.float())


class Accuracy(Part):
    takes: Mapping[str, ValueType] = {"scores": ValueType(ARRAY), "target": ValueType(IDS, refers=CLASSES)}

    def __call__(self, scores: Any, target: Any, target_mask: Any = None) -> dict[str, float]:
        counted = target != IGNORED
        if target_mask is not None:
            counted &= target_mask
        right = (scores.argmax(dim=-1) == target) & counted
        return {"accuracy": float(right.sum()) / max(1, int(counted.sum()))}
