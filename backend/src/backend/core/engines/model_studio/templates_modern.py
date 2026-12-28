"""Starter graphs of recent architectures: a looped Transformer, a latent-attention mixture-of-experts decoder, a
differential Transformer, a Mamba and attention hybrid, and a small diffusion Transformer (DiT).

The language models take and return what the ones of ``templates_language`` do (token ids in, tied logits out). The DiT
takes a noisy image and its timestep and returns an image, which the diffusion and flow-matching programs both train.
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
DIT_IMAGE, DIT_PATCH, DIT_DEPTH = 32, 4, 4
CLIP_FRAMES, CUBE_FRAMES = 8, 2  # of the video diffusion Transformer
DIT_FEATURES = 16  # channels per pixel before the last layer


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


def tiny_dit() -> dict[str, Any]:
    g = _Graph(
        "tiny_dit",
        f"Diffusion Transformer (DiT, small): {DIT_PATCH} x {DIT_PATCH} patches of a noisy {DIT_IMAGE} x {DIT_IMAGE} "
        f"image, learned positions, {DIT_DEPTH} blocks conditioned on the timestep through adaLN-Zero, a linear "
        "layer back to pixels and a convolution that blends the patches. Train it with the diffusion program (it predicts noise) or flow matching (velocity).",
        [
            {"name": "x", "type": {"dtype": "float32", "shape": ["B", 3, DIT_IMAGE, DIT_IMAGE]}},
            {"name": "t", "type": {"dtype": "float32", "shape": ["B"]}},
        ],
        {"B": {"kind": "batch", "min": 1, "example": 16}},
    )
    patch = {"in_channels": 3, "embed_dim": WIDTH, "patch_size": DIT_PATCH}
    x = g.add("patches", "pack.vision.PatchEmbedding@1", patch, {"x": "$in:x"})
    tokens = (DIT_IMAGE // DIT_PATCH) ** 2
    x = g.add("positions", "core.nn.PositionalEmbedding@1", {"max_len": tokens, "dim": WIDTH}, {"x": x})
    time = g.add("time", "pack.diffusion.TimestepEmbedding@1", {"dim": 128, "hidden": WIDTH}, {"t": "$in:t"}, side=1)
    block = {"d_model": WIDTH, "num_heads": HEADS, "hidden": 4 * WIDTH}
    for i in range(1, DIT_DEPTH + 1):
        x = g.add(f"block{i}", "pack.diffusion.DiTBlock@1", block, {"x": x, "cond": time})
    x = g.add("norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH, "eps": 1e-6}, {"x": x})
    pixels = {"dim": WIDTH, "channels": DIT_FEATURES, "patch_size": DIT_PATCH, "image_size": DIT_IMAGE}
    x = g.add("pixels", "pack.vision.Unpatchify@1", pixels, {"x": x})
    x = g.add("act", "core.act.SiLU@1", {}, {"x": x})
    # Each patch is turned into pixels on its own; this layer sees across the patch borders, which would show as tiles.
    blend = {"in_channels": DIT_FEATURES, "out_channels": 3, "kernel_size": 3, "padding": 1}
    return g.package({"prediction": g.add("blend", "core.nn.Conv2d@1", blend, {"x": x})})


def video_dit() -> dict[str, Any]:
    g = _Graph(
        "video_dit",
        f"Video diffusion Transformer (small): a noisy clip of {CLIP_FRAMES} frames of {DIT_IMAGE} x {DIT_IMAGE} pixels is "
        f"cut into cubes of {CUBE_FRAMES} frames by {DIT_PATCH} x {DIT_PATCH} pixels. Every cube attends to every other one "
        "in space and time, so the frames fit together. Train it with flow matching (velocity) or diffusion (noise).",
        [
            {"name": "x", "type": {"dtype": "float32", "shape": ["B", 3, CLIP_FRAMES, DIT_IMAGE, DIT_IMAGE]}},
            {"name": "t", "type": {"dtype": "float32", "shape": ["B"]}},
        ],
        {"B": {"kind": "batch", "min": 1, "example": 8}},
    )
    cube = {"kernel_size": DIT_PATCH, "stride": DIT_PATCH, "kernel_size_time": CUBE_FRAMES, "stride_time": CUBE_FRAMES}
    x = g.add("cubes", "core.nn.Conv3d@1", {"in_channels": 3, "out_channels": WIDTH, **cube}, {"x": "$in:x"})
    x = g.add("line_up", "core.tensor.Flatten@1", {"start_dim": 2}, {"x": x})
    x = g.add("tokens", "core.tensor.permute@1", {"dims": [0, 2, 1]}, {"x": x})
    tokens = (CLIP_FRAMES // CUBE_FRAMES) * (DIT_IMAGE // DIT_PATCH) ** 2
    x = g.add("positions", "core.nn.PositionalEmbedding@1", {"max_len": tokens, "dim": WIDTH}, {"x": x})
    time = g.add("time", "pack.diffusion.TimestepEmbedding@1", {"dim": 128, "hidden": WIDTH}, {"t": "$in:t"}, side=1)
    block = {"d_model": WIDTH, "num_heads": HEADS, "hidden": 4 * WIDTH}
    for i in range(1, DIT_DEPTH + 1):
        x = g.add(f"block{i}", "pack.diffusion.DiTBlock@1", block, {"x": x, "cond": time})
    x = g.add("norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH, "eps": 1e-6}, {"x": x})
    size = {"image_size": DIT_IMAGE, "frames": CLIP_FRAMES, "patch_size": DIT_PATCH, "patch_frames": CUBE_FRAMES}
    x = g.add("pixels", "pack.vision.UnpatchifyClip@1", {"dim": WIDTH, "channels": DIT_FEATURES, **size}, {"x": x})
    x = g.add("act", "core.act.SiLU@1", {}, {"x": x})
    # As in tiny_dit: blends the borders of the cubes, here in space and in time.
    blend = {"in_channels": DIT_FEATURES, "out_channels": 3, "kernel_size": 3, "padding": 1}
    blend |= {"kernel_size_time": 3, "padding_time": 1}
    return g.package({"prediction": g.add("blend", "core.nn.Conv3d@1", blend, {"x": x})})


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
        {
            "id": "tiny_dit",
            "name": "Diffusion Transformer (DiT)",
            "modality": "vision",
            "task": "Image generation",
            "task_id": "diffusion",
            "description": "Generates 32 × 32 images; train it with the diffusion or the flow-matching program.",
            "rank": 1,
            "package": tiny_dit(),
        },
        {
            "id": "video_dit",
            "name": "Video diffusion Transformer",
            "modality": "video",
            "task": "Video generation",
            "task_id": "flow_matching",
            "description": f"Generates clips of {CLIP_FRAMES} frames of 32 × 32 with attention across space and time.",
            "rank": 3,
            "package": video_dit(),
        },
    ]
