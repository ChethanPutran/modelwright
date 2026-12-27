"""Validation passes P4 (backend capability) and P5 (device, precision, memory) for a run target (d09 §11)."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from backend.core.engines.model_studio.config import GraphTarget
from backend.core.engines.model_studio.validator import GRAPH_IN, SUBGRAPH_CATEGORY, Analysis

logger = logging.getLogger(__name__)

# Components whose modules contain nn.Linear layers, which dynamic int8 quantization converts (graph_runtime).
INT8_COMPONENTS = {
    "core.nn.Linear",
    "core.attn.MultiheadSelfAttention",
    "core.attn.TransformerEncoderLayer",
    "core.attn.TransformerDecoderLayer",
    "core.attn.CrossAttention",
    "pack.diffusion.TimestepEmbedding",
    "pack.gnn.GraphConv",
}
PRECISION_BYTES = {"fp32": 4, "bf16": 2, "fp16": 2}


@dataclass
class Host:
    """What this server offers; measured once per check so tests can pass their own."""

    cuda: bool
    bf16_cuda: bool
    cuda_memory: int | None
    ram: int

    @classmethod
    def detect(cls) -> Host:
        import psutil
        import torch

        cuda = torch.cuda.is_available()
        return cls(
            cuda=cuda,
            bf16_cuda=bool(cuda and torch.cuda.is_bf16_supported()),
            cuda_memory=torch.cuda.get_device_properties(0).total_memory if cuda else None,
            ram=psutil.virtual_memory().total,
        )


def _leaf_components(a: Analysis, owner: str | None = None) -> Iterator[tuple[str, Any]]:
    """Library components of the analysed definition and, recursively, of its subgraph instances. Diagnostics go on
    the top-level node (``owner``), the one the user sees on the canvas."""
    for node_id, comp in a.components.items():
        if comp.category == SUBGRAPH_CATEGORY:
            inner = a.subgraphs.get(node_id)
            if inner is not None:
                yield from _leaf_components(inner, owner or node_id)
            continue
        yield owner or node_id, comp


def _gib(n: float) -> str:
    return f"{n / 2**30:.1f} GiB"


def check_target(a: Analysis, target: GraphTarget, summary: dict[str, Any], host: Host | None = None) -> dict[str, Any]:
    """Add P4/P5 diagnostics to ``a`` and return the target section of the report."""
    host = host or Host.detect()
    device = "cuda" if target.device == "cuda" or (target.device == "auto" and host.cuda) else "cpu"

    # P4: backend capability (a subgraph instance is checked through the nodes inside it)
    leaves = list(_leaf_components(a))
    for node_id, comp in leaves:
        if comp.member is None and comp.call is None:
            a.add("E-BACKEND-001", f"{comp.label} has no PyTorch lowering, so it cannot be built", node=node_id)
    if target.backend == "onnx":
        for (node, port), t in a.types.items():
            if node != GRAPH_IN:
                continue
            fixed = [str(d) for d in t.shape[1:] if not d.is_number]
            if fixed:
                a.add(
                    "W-BACKEND-101",
                    f"Input '{port}' has symbolic dims {', '.join(fixed)} after the batch; the ONNX export keeps "
                    "only the batch dimension dynamic, so they are fixed to their example values",
                    port=port,
                )
    if target.backend == "torch_int8" and not any(c.id in INT8_COMPONENTS for _, c in leaves):
        a.add(
            "E-BACKEND-001",
            "Dynamic int8 quantization converts Linear layers (also inside attention and transformer layers) and "
            "this graph has none; choose pruning or bf16 in the optimization stage",
        )

    # P5: device and precision
    if device == "cuda" and not host.cuda:
        a.add("E-DEVICE-001", "The target asks for a CUDA GPU and this server has none; choose cpu or auto")
    if target.precision == "fp16" and device == "cpu":
        a.add("E-DEVICE-002", "fp16 needs a CUDA GPU; use bf16 on CPU")
    if target.precision == "bf16" and device == "cuda" and host.cuda and not host.bf16_cuda:
        a.add("E-DEVICE-002", "This GPU does not support bf16 (needs compute capability 8.0 or later); use fp16")
    if target.backend == "torch_int8" and device == "cuda":
        a.add("E-DEVICE-002", "Dynamic int8 quantized models run on CPU only; choose cpu or auto")

    available = host.cuda_memory if device == "cuda" and host.cuda_memory else host.ram
    estimate = summary.get("training_bytes_estimate")
    scaled = None
    if estimate is not None:
        # The report's estimate is fp32; low precision halves activations, weights and gradients
        # (optimizer state stays fp32 under mixed precision).
        activations = summary.get("activation_bytes") or 0
        weights = summary.get("weights_bytes") or 0
        ratio = PRECISION_BYTES[target.precision] / 4
        scaled = int(estimate - (1 - ratio) * (2 * activations + 2 * weights))
        if scaled > target.memory_fraction * available:
            a.add(
                "W-MEM-101",
                f"Training needs about {_gib(scaled)} at the example batch size, more than "
                f"{target.memory_fraction:.0%} of the {_gib(available)} of {device.upper()} memory; "
                "lower the batch size or the model size",
            )
    return {
        **target.model_dump(),
        "resolved_device": device,
        "device_memory_bytes": available,
        "training_bytes_estimate": scaled,
    }
