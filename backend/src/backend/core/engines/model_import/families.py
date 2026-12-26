"""Model-family modules (Hugging Face transformers, timm) rebuilt from MGIR components.

``expand`` turns one library module into the component steps that compute the same thing (a GPT-2 attention is a
self-attention followed by a dropout) and says which original weights each step takes, so the graph is editable inside
instead of holding one library module. Classes are matched by their full name: neither library is imported here, and a
subclass, which may change ``forward``, does not match. A rule returns None when the module's settings change what it
computes in a way the components do not reproduce; the module then becomes a library-backed node (D2).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

INPUT = "x"  # the module's input, as a step input
ATTENTION = "core.attn.MultiheadSelfAttention@1"


@dataclass(frozen=True)
class Weight:
    """A step weight taken from the module's ``sources`` (joined on dim 0 when several), transposed when asked."""

    sources: tuple[str, ...]
    transpose: bool = False


@dataclass(frozen=True)
class Step:
    """One component node; ``inputs`` name earlier steps or ``INPUT``. The last step's output is the module's."""

    name: str
    op: str
    params: dict[str, Any]
    inputs: tuple[str, ...] = (INPUT,)
    weights: dict[str, Weight] = field(default_factory=dict)


def _dropout(p: float, after: str) -> list[Step]:
    return [Step("dropout", "core.nn.Dropout@1", {"p": float(p)}, (after,))] if p else []


def _attention(m: Any, heads: int, dropout: float, bias: bool, causal: bool, weights: dict[str, Weight]) -> Step:
    params = {"embed_dim": m, "num_heads": heads, "dropout": float(dropout), "bias": bias, "causal": causal}
    return Step("attention", ATTENTION, params, weights=weights)


def _joined(prefix: str, names: tuple[str, str, str], out: str, bias: bool) -> dict[str, Weight]:
    """Separate query, key and value projections as the packed ``in_proj`` of ``nn.MultiheadAttention``."""
    weights = {}
    for kind in ("weight", "bias") if bias else ("weight",):
        weights[f"in_proj_{kind}"] = Weight(tuple(f"{prefix}{n}.{kind}" for n in names))
        weights[f"out_proj.{kind}"] = Weight((f"{out}.{kind}",))
    return weights


def _bert_attention(m: Any) -> list[Step] | None:
    inner, output = m.self, m.output
    width = output.dense.out_features
    if m.is_cross_attention or inner.is_causal or inner.is_decoder or inner.all_head_size != width:
        return None
    weights = _joined("self.", ("query", "key", "value"), "output.dense", bias=True)
    attention = _attention(width, inner.num_attention_heads, inner.dropout.p, True, False, weights)
    dropout = _dropout(output.dropout.p, "attention")
    norm = {f"{k}": Weight((f"output.LayerNorm.{k}",)) for k in ("weight", "bias")}
    return [
        attention,
        *dropout,
        Step("add", "core.math.add@1", {}, (dropout[0].name if dropout else "attention", INPUT)),
        Step(
            "norm",
            "core.nn.LayerNorm@1",
            {"normalized_shape": width, "eps": float(output.LayerNorm.eps)},
            ("add",),
            norm,
        ),
    ]


def _vit_attention(m: Any) -> list[Step] | None:
    width = m.o_proj.out_features
    if m.num_attention_heads * m.head_dim != width or m.q_proj.bias is None:  # the output projection always has a bias
        return None
    weights = _joined("", ("q_proj", "k_proj", "v_proj"), "o_proj", bias=True)
    return [_attention(width, m.num_attention_heads, m.attention_dropout, True, False, weights)]


def _vit_embeddings(m: Any) -> list[Step] | None:
    projection = m.patch_embeddings.projection
    patch = projection.kernel_size[0]
    if m.mask_token is not None or tuple(projection.kernel_size) != (patch, patch):
        return None
    width, tokens = projection.out_channels, m.position_embeddings.shape[1]
    return [
        Step(
            "patches",
            "pack.vision.PatchEmbedding@1",
            {"in_channels": projection.in_channels, "embed_dim": width, "patch_size": patch},
            weights={f"proj.{k}": Weight((f"patch_embeddings.projection.{k}",)) for k in ("weight", "bias")},
        ),
        Step(
            "positions",
            "pack.vision.ClassTokenPosition@1",
            {"dim": width, "tokens": tokens},
            ("patches",),
            {"cls": Weight(("cls_token",)), "positions": Weight(("position_embeddings",))},
        ),
        *_dropout(m.dropout.p, "positions"),
    ]


def _gpt2_attention(m: Any) -> list[Step] | None:
    if m.is_cross_attention or not m.scale_attn_weights or m.scale_attn_by_inverse_layer_idx:
        return None
    if m.reorder_and_upcast_attn:
        return None
    weights = {
        "in_proj_weight": Weight(("c_attn.weight",), transpose=True),
        "in_proj_bias": Weight(("c_attn.bias",)),
        "out_proj.weight": Weight(("c_proj.weight",), transpose=True),
        "out_proj.bias": Weight(("c_proj.bias",)),
    }
    attention = _attention(m.embed_dim, m.num_heads, m.attn_dropout.p, True, True, weights)
    return [attention, *_dropout(m.resid_dropout.p, "attention")]


def _conv1d(m: Any) -> list[Step]:
    """GPT-2's ``Conv1D``: a Linear whose weight is stored transposed."""
    weights = {"weight": Weight(("weight",), transpose=True), "bias": Weight(("bias",))}
    return [
        Step("linear", "core.nn.Linear@1", {"in_features": m.nx, "out_features": m.nf, "bias": True}, (INPUT,), weights)
    ]


def _llama_attention(m: Any) -> list[Step] | None:
    config = m.config
    rope = getattr(config, "rope_parameters", None) or {}
    width = config.hidden_size
    if m.head_dim * config.num_attention_heads != width or rope.get("rope_type", "default") != "default":
        return None
    if "rope_theta" not in rope or float(rope.get("partial_rotary_factor", 1.0)) != 1.0:
        return None
    bias = m.q_proj.bias is not None
    weights = {
        f"{ours}.{kind}": Weight((f"{theirs}.{kind}",))
        for ours, theirs in (("q_proj", "q_proj"), ("k_proj", "k_proj"), ("v_proj", "v_proj"), ("out_proj", "o_proj"))
        for kind in (("weight", "bias") if bias else ("weight",))
    }
    step = _attention(width, config.num_attention_heads, m.attention_dropout, bias, True, weights)
    step.params.update(num_kv_heads=config.num_key_value_heads, rope=True, rope_base=float(rope["rope_theta"]))
    return [step]


def _rms_norm(m: Any) -> list[Step]:
    params = {"normalized_shape": int(m.weight.shape[0]), "eps": float(m.variance_epsilon)}
    return [Step("norm", "core.nn.RMSNorm@1", params, (INPUT,), {"weight": Weight(("weight",))})]


def _tanh_gelu(m: Any) -> list[Step]:
    return [Step("act", "core.act.GELU@1", {"approximate": "tanh"})]


def _timm_attention(m: Any) -> list[Step] | None:
    width = m.qkv.in_features
    plain = all(isinstance(part, nn.Identity) for part in (m.q_norm, m.k_norm, m.norm))
    if not plain or getattr(m, "gate", None) is not None or m.attn_dim != width or m.proj.out_features != width:
        return None
    bias = m.qkv.bias is not None
    if bias != (m.proj.bias is not None):
        return None
    weights = {
        f"{ours}{kind}": Weight((f"{theirs}.{kind}",))
        for ours, theirs in (("in_proj_", "qkv"), ("out_proj.", "proj"))
        for kind in (("weight", "bias") if bias else ("weight",))
    }
    attention = _attention(width, m.num_heads, m.attn_drop.p, bias, False, weights)
    return [attention, *_dropout(m.proj_drop.p, "attention")]


def _timm_layer_norm(m: Any) -> list[Step] | None:
    if len(m.normalized_shape) != 1 or not m.elementwise_affine or m.bias is None:
        return None
    params = {"normalized_shape": int(m.normalized_shape[0]), "eps": float(m.eps)}
    return [Step("norm", "core.nn.LayerNorm@1", params, (INPUT,), {k: Weight((k,)) for k in ("weight", "bias")})]


_HF = "transformers.models"
FAMILIES: dict[str, Callable[[Any], list[Step] | None]] = {
    f"{_HF}.bert.modeling_bert.BertAttention": _bert_attention,
    f"{_HF}.vit.modeling_vit.ViTAttention": _vit_attention,
    f"{_HF}.vit.modeling_vit.ViTEmbeddings": _vit_embeddings,
    f"{_HF}.gpt2.modeling_gpt2.GPT2Attention": _gpt2_attention,
    f"{_HF}.llama.modeling_llama.LlamaAttention": _llama_attention,
    f"{_HF}.llama.modeling_llama.LlamaRMSNorm": _rms_norm,
    f"{_HF}.t5.modeling_t5.T5LayerNorm": _rms_norm,
    "transformers.pytorch_utils.Conv1D": _conv1d,
    "transformers.activations.NewGELUActivation": _tanh_gelu,
    "transformers.activations.GELUTanh": _tanh_gelu,
    "timm.layers.attention.Attention": _timm_attention,
    "timm.layers.norm.LayerNorm": _timm_layer_norm,
}
# Modules whose forward adds ``nn.Embedding(positions 0..T-1)`` to the token embeddings: the owner's class -> the name
# of that embedding. Other models offset their positions (RoBERTa, OPT), so only listed ones map.
POSITION_TABLES = {f"{_HF}.gpt2.modeling_gpt2.GPT2Model": "wpe"}


def class_name(module: nn.Module) -> str:
    return f"{type(module).__module__}.{type(module).__qualname__}"


def in_family(module: nn.Module) -> bool:
    return class_name(module) in FAMILIES


def expand(module: nn.Module, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> list[Step] | None:
    """The component steps equal to ``module`` as it was called, or None. A mask given to the call was computed
    outside the graph and is not one the components apply, so such a call does not map."""
    rule = FAMILIES.get(class_name(module))
    if rule is None or kwargs.get("attention_mask") is not None:
        return None
    if any(isinstance(a, torch.Tensor) for a in args[1:]):
        return None
    return rule(module)
