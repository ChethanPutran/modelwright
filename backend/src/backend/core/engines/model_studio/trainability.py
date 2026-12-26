"""What each node of a graph is, for training: a component, a library module or neither (D3).

The import analysis lists it for every imported node, and the validation report carries it per node, so the editor
shows before a run starts which parts will not train.
"""

from __future__ import annotations

from typing import Literal

from backend.core.engines.model_studio.external import EXTRA_KEY, is_external
from backend.core.engines.model_studio.mgir import Node

Backing = Literal["component", "library", "not_trainable"]


def node_backing(node: Node) -> tuple[Backing, str]:
    """How ``node`` is computed, and the reason when it is not an ordinary component."""
    if is_external(node.op):
        details = (node.model_extra or {}).get(EXTRA_KEY) or {}
        reason = str(details.get("reason") or "this part has no PyTorch code here")
        return "not_trainable", f"Not trainable: {reason}. Replace it with components before training."
    if node.op.startswith("core.library."):
        path = node.params.get("class_path", "")
        return "library", f"Library module {path}: it trains, but its inside is not shown."
    return "component", ""
