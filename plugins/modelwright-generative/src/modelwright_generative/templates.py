"""The starter graph of a small diffusion Transformer (DiT): it takes a noisy image and its timestep and returns an image,
which the diffusion and flow-matching programs both train."""

from __future__ import annotations

from typing import Any

from backend.core.engines.model_studio.templates_language import HEADS, WIDTH, _Graph
from modelwright_generative.templates_shared import DIT_DEPTH, DIT_FEATURES, DIT_IMAGE, DIT_PATCH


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


def picture_templates() -> list[dict[str, Any]]:
    """Gallery entries (the fields of ``model_studio.templates._templates``)."""
    return [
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
    ]
