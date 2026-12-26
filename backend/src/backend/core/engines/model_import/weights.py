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


def binding_options(binding: list[Any]) -> dict[str, Any]:
    """The third element of a binding ``[key, shape, options]``: ``join`` (more keys, concatenated on dim 0, each of
    the same shape), ``transpose``, and ``also`` (other names of a tied weight)."""
    options: dict[str, Any] = binding[-1] if isinstance(binding[-1], dict) else {}
    return options


def binding_names(binding: list[Any]) -> list[str]:
    """Every original weight a binding copies."""
    return [binding[0], *binding_options(binding).get("join", [])]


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
    prefixes = {name.split(".", 1)[0] for b in bindings.values() for name in binding_names(b) if "." in name}
    bound: dict[str, torch.Tensor] = {}
    missing = mismatched = 0
    for key, binding in bindings.items():
        extra = binding_options(binding)
        found = [_lookup(state, name, prefixes) for name in (binding[0], *extra.get("join", []))]
        if found == [None]:  # a tied weight is stored once, under one of its names
            found = [next((t for n in extra.get("also", []) if (t := _lookup(state, n, prefixes)) is not None), None)]
        parts = [t for t in found if t is not None]
        if len(parts) != len(found):
            missing += 1
        elif any(list(t.shape) != list(binding[1]) for t in parts):
            mismatched += 1
        else:
            tensor = torch.cat(parts) if len(parts) > 1 else parts[0]
            bound[key] = (tensor.t() if extra.get("transpose") else tensor).contiguous()
    return bound, {"bound": len(bound), "missing": missing, "mismatched": mismatched}
