"""Starter graphs of recent architectures: a looped Transformer, a latent-attention mixture-of-experts decoder, a
differential Transformer, and a Mamba and attention hybrid. They take and return what the language models of
``templates_language`` do (token ids in, tied logits out).
"""

from __future__ import annotations

from typing import Any

from backend.core.engines.model_studio.templates_language import (
    BLOCK,
    HEADS,
    WIDTH,
    _Graph,
    _residual,
    _tied_head,
    _token_graph,
)

SWIGLU_HIDDEN = 344  # about 8/3 of the width, the usual SwiGLU size
RMS_NORM = "core.nn.RMSNorm@1"
KV_RANK = 32


def _swiglu(g: _Graph, prefix: str, x: str) -> str:
    mlp = {"dim": WIDTH, "hidden": SWIGLU_HIDDEN, "activation": "swiglu"}
    return _residual(g, prefix, x, RMS_NORM, ("core.nn.GatedMLP@1", mlp))


def looped_transformer() -> dict[str, Any]:
    g, x = _token_graph(
        "looped_transformer",
        "Looped Transformer: two causal blocks (rotary attention and SwiGLU) run four times with the same weights, the "
        "input added again before every pass. It computes like eight layers with the parameters of two; change loops "
        "to trade time for depth.",
    )
    params = {"d_model": WIDTH, "num_heads": HEADS, "hidden": SWIGLU_HIDDEN, "layers": 2, "loops": 4}
    x = g.add("loop", "pack.loop.LoopedTransformer@1", params, {"x": x})
    return g.package({"logits": _tied_head(g, x, RMS_NORM)})


def latent_moe_decoder() -> dict[str, Any]:
    g, x = _token_graph(
        "latent_moe_decoder",
        "DeepSeek-style decoder: latent attention (keys and values from a 32-wide latent) and top-2 of 4 experts per "
        "block. The blocks' load-balancing losses are summed into aux_loss, which training adds to the loss.",
    )
    attention = {"d_model": WIDTH, "num_heads": HEADS, "kv_rank": KV_RANK}
    experts = {"dim": WIDTH, "hidden": 256, "num_experts": 4, "top_k": 2}
    aux: list[str] = []
    for i in (1, 2):
        x = _residual(g, f"attn{i}", x, RMS_NORM, ("pack.attn.LatentAttention@1", attention))
        x = _residual(g, f"moe{i}", x, RMS_NORM, ("pack.moe.MixtureOfExperts@1", experts))
        aux.append(f"moe{i}_mix:aux_loss")
    total = g.add("aux_total", "core.math.add@1", {}, {"a": aux[0], "b": aux[1]}, side=2)
    return g.package({"logits": _tied_head(g, x, RMS_NORM), "aux_loss": total})


def differential_transformer() -> dict[str, Any]:
    g, x = _token_graph(
        "differential_transformer",
        "Differential Transformer: every head subtracts a second attention map from its first to cancel attention on "
        "irrelevant tokens; learned positions and SwiGLU feed-forward blocks.",
    )
    x = g.add("positions", "core.nn.PositionalEmbedding@1", {"max_len": BLOCK, "dim": WIDTH}, {"x": x})
    attention = {"d_model": WIDTH, "num_heads": HEADS}
    for i in (1, 2):
        x = _residual(g, f"attn{i}", x, RMS_NORM, ("pack.attn.DifferentialAttention@1", attention))
        x = _swiglu(g, f"mlp{i}", x)
    return g.package({"logits": _tied_head(g, x, RMS_NORM)})


def hybrid_mamba() -> dict[str, Any]:
    g, x = _token_graph(
        "hybrid_mamba",
        "Hybrid decoder (Jamba and Granite 4 style): two Mamba blocks, then one block of rotary grouped-query "
        "attention, each with a SwiGLU feed-forward. The state-space blocks are linear in the sequence length.",
    )
    for i in (1, 2):
        x = _residual(g, f"mamba{i}", x, RMS_NORM, ("pack.ssm.MambaBlock@1", {"d_model": WIDTH}))
        x = _swiglu(g, f"mamba{i}_mlp", x)
    attention = {
        "embed_dim": WIDTH,
        "num_heads": HEADS,
        "num_kv_heads": HEADS // 2,
        "causal": True,
        "rope": True,
        "bias": False,
    }
    x = _residual(g, "attn", x, RMS_NORM, ("core.attn.MultiheadSelfAttention@1", attention))
    x = _swiglu(g, "attn_mlp", x)
    return g.package({"logits": _tied_head(g, x, RMS_NORM)})


def modern_templates() -> list[dict[str, Any]]:
    """Gallery entries (the fields of ``templates._templates``)."""
    lm = {"modality": "text", "task": "Language modeling", "task_id": "language_modeling"}
    return [
        {
            "id": "looped_transformer",
            "name": "Looped Transformer",
            **lm,
            "description": "Two blocks applied four times with shared weights and input injection.",
            "rank": 5,
            "package": looped_transformer(),
        },
        {
            "id": "latent_moe_decoder",
            "name": "Latent attention + MoE decoder",
            **lm,
            "description": "DeepSeek-style: compressed keys and values, and routed experts.",
            "rank": 6,
            "package": latent_moe_decoder(),
        },
        {
            "id": "differential_transformer",
            "name": "Differential Transformer",
            **lm,
            "description": "Heads that subtract a second attention map to cancel noise.",
            "rank": 7,
            "package": differential_transformer(),
        },
        {
            "id": "hybrid_mamba",
            "name": "Mamba + attention hybrid",
            **lm,
            "description": "Mostly state-space blocks with one attention block, as in Jamba and Granite 4.",
            "rank": 8,
            "package": hybrid_mamba(),
        },
    ]
