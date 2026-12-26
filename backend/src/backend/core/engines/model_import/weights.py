"""Copy a downloaded checkpoint's weights onto an imported graph's nodes (by the bindings of the analysis).

A torch checkpoint is read with ``weights_only=True`` (ISS-0003). A weight binds when the checkpoint has its original
key (also tried without, or with, the model's first prefix, since Hub checkpoints of a base model lack the task
model's prefix) and the shape matches. The result is a safetensors file keyed like the generated module's state dict.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)


def _load(path: Path, fmt: str) -> dict[str, torch.Tensor]:
    if fmt == "safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"{path.name} is not a state dict")
    return {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}


def _lookup(state: dict[str, torch.Tensor], key: str, prefixes: set[str]) -> torch.Tensor | None:
    if key in state:
        return state[key]
    head, _, rest = key.partition(".")
    if rest and head in prefixes and rest in state:
        return state[rest]
    for prefix in prefixes:
        if f"{prefix}.{key}" in state:
            return state[f"{prefix}.{key}"]
    return None


def bind_weights(checkpoint: Path, fmt: str, bindings: dict[str, list[Any]], out: Path) -> dict[str, int]:
    """Write the bound weights to ``out``; returns counts of bound, missing and mismatched weights."""
    from safetensors.torch import save_file

    bound, counts = bind_state(_load(checkpoint, fmt), bindings)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(bound, str(out))
    logger.info(
        "Bound %d weight(s) to %s (%d missing, %d of another shape)",
        counts["bound"], out, counts["missing"], counts["mismatched"],
    )
    return counts


def bind_state(
    state: dict[str, torch.Tensor], bindings: dict[str, list[Any]]
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """The graph's state dict taken from a library model's ``state``, and the bound / missing / mismatched counts."""
    prefixes = {original.split(".", 1)[0] for original, _ in bindings.values() if "." in original}
    bound: dict[str, torch.Tensor] = {}
    missing = mismatched = 0
    for key, (original, shape) in bindings.items():
        tensor = _lookup(state, original, prefixes)
        if tensor is None:
            missing += 1
        elif list(tensor.shape) != list(shape):
            mismatched += 1
        else:
            bound[key] = tensor.contiguous()
    return bound, {"bound": len(bound), "missing": missing, "mismatched": mismatched}
