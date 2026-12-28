"""Starter graphs that make video as tokens: a clip tokenizer, a decoder that writes tokens in order, an encoder that fills
in hidden ones, and a world model that continues a clip as actions say (programs of ``token_programs``)."""

from __future__ import annotations

from typing import Any

from backend.core.engines.model_studio.templates_language import HEADS, WIDTH, _Graph
from backend.core.engines.model_studio.templates_modern import DIT_FEATURES, DIT_IMAGE, DIT_PATCH
from backend.core.engines.model_studio.templates_video import (
    CLIP,
    CLIP_FRAMES,
    CUBE_FRAMES,
    VAE_WIDTH,
    _blended,
    _clip_from_tokens,
    _conv_residual,
    _same_size,
)

QUANT_CHANNELS, QUANT_LEVELS = 4, 5
TOKENS = QUANT_LEVELS**QUANT_CHANNELS  # the vocabulary of the tokenizer
CLIP_TOKENS = (CLIP_FRAMES // CUBE_FRAMES) * (DIT_IMAGE // DIT_PATCH) ** 2
LAYERS = 4
ACTIONS, ACTION_STEPS = (
    5,
    CLIP_FRAMES // CUBE_FRAMES - 1,
)  # stay and four directions; one for every pair of frames to come
FFN = 4 * WIDTH


def video_tokenizer() -> dict[str, Any]:
    g = _Graph(
        "video_tokenizer",
        f"Video tokenizer (small): a clip of {CLIP_FRAMES} frames of {DIT_IMAGE} x {DIT_IMAGE} pixels becomes {CLIP_TOKENS} "
        f"tokens out of {TOKENS}, one for every cube of {CUBE_FRAMES} frames by {DIT_PATCH} x {DIT_PATCH} pixels, and is "
        "rebuilt from them. Train it with the tokenizer program, then let a token generator write clips.",
        [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 3, CLIP_FRAMES, DIT_IMAGE, DIT_IMAGE]}}],
        {"B": {"kind": "batch", "min": 1, "example": 8}},
    )
    cube = {"kernel_size": DIT_PATCH, "stride": DIT_PATCH, "kernel_size_time": CUBE_FRAMES, "stride_time": CUBE_FRAMES}
    x = g.add("cubes", "core.nn.Conv3d@1", {"in_channels": 3, "out_channels": VAE_WIDTH, **cube}, {"x": "$in:x"})
    x = _conv_residual(g, "encode", x)
    narrow = {"in_channels": VAE_WIDTH, "out_channels": QUANT_CHANNELS, "kernel_size": 1, "kernel_size_time": 1}
    x = g.add("narrow", "core.nn.Conv3d@1", narrow, {"x": x})
    quantizer = {"channels": QUANT_CHANNELS, "levels": QUANT_LEVELS}
    x = g.add("quantize", "pack.quant.FiniteScalar@1", quantizer, {"x": x})
    y = g.add("widen", "core.nn.Conv3d@1", _same_size(QUANT_CHANNELS, VAE_WIDTH), {"x": x})
    y = _conv_residual(g, "decode1", y)
    y = _conv_residual(g, "decode2", y)
    y = g.add("line_up", "core.tensor.Flatten@1", {"start_dim": 2}, {"x": y})
    y = g.add("tokens", "core.tensor.permute@1", {"dims": [0, 2, 1]}, {"x": y})
    recon = _blended(g, _clip_from_tokens(g, y, CLIP, VAE_WIDTH, DIT_FEATURES))
    return g.package({"recon": recon, "codes": "quantize:codes"})


def _token_model(name: str, description: str, causal: bool, actions: bool = False) -> dict[str, Any]:
    """Transformer layers of our own over a clip's tokens, up to the scores of every token and the extra one."""
    inputs = [{"name": "tokens", "type": {"dtype": "int64", "shape": ["B", "T"]}}]
    if actions:
        inputs.append({"name": "action", "type": {"dtype": "int64", "shape": ["B", ACTION_STEPS]}})
    g = _Graph(
        name,
        description,
        inputs,
        {
            "B": {"kind": "batch", "min": 1, "example": 8},
            "T": {"kind": "seq", "min": 1, "example": CLIP_TOKENS, "max": CLIP_TOKENS},
        },
    )
    x = g.add(
        "embed", "core.nn.Embedding@1", {"num_embeddings": TOKENS + 1, "embedding_dim": WIDTH}, {"x": "$in:tokens"}
    )
    x = g.add("places", "core.nn.PositionalEmbedding@1", {"max_len": CLIP_TOKENS, "dim": WIDTH}, {"x": x})
    layer = {"d_model": WIDTH, "nhead": HEADS, "dim_feedforward": FFN, "dropout": 0.1, "activation": "gelu"}
    layer["norm_first"] = True
    sources: dict[str, str] = {}
    if actions:
        embed = {"num_embeddings": ACTIONS, "embedding_dim": WIDTH}
        y = g.add("actions", "core.nn.Embedding@1", embed, {"x": "$in:action"}, side=1)
        places = {"max_len": ACTION_STEPS, "dim": WIDTH}
        sources["memory"] = g.add("action_order", "core.nn.PositionalEmbedding@1", places, {"x": y}, side=1)
    op = "core.attn.TransformerDecoderLayer@1" if causal else "core.attn.TransformerEncoderLayer@1"
    if causal:
        layer |= {"causal": True, "cross_attention": actions}
    for i in range(1, LAYERS + 1):
        x = g.add(f"layer{i}", op, layer, {"x": x, **sources})
    x = g.add("norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": x})
    return g.package(
        {"scores": g.add("head", "core.nn.Linear@1", {"in_features": WIDTH, "out_features": TOKENS + 1}, {"x": x})}
    )


def video_token_writer() -> dict[str, Any]:
    return _token_model(
        "video_token_writer",
        f"Autoregressive video (small): writes the {CLIP_TOKENS} tokens of a clip one after another, as a language model "
        "writes words. Train the video tokenizer first, then this with *Token generation, one by one*.",
        causal=True,
    )


def masked_video_generator() -> dict[str, Any]:
    return _token_model(
        "masked_video_generator",
        f"Masked video generation (small): sees all {CLIP_TOKENS} tokens of a clip, some of them hidden, and fills those in. "
        "It makes a clip in about twelve passes. Train the video tokenizer first, then this with *Token generation by "
        "filling in*.",
        causal=False,
    )


def video_world_model() -> dict[str, Any]:
    return _token_model(
        "video_world_model",
        "Video world model (small): sees the first two frames and a list of actions, and writes the frames that follow. "
        f"Train the video tokenizer first, then this with *Token generation, one by one* and the program setting "
        f"keep={(DIT_IMAGE // DIT_PATCH) ** 2} (the tokens of the first two frames).",
        causal=True,
        actions=True,
    )


def token_templates() -> list[dict[str, Any]]:
    """Gallery entries (the fields of ``templates._templates``)."""
    return [
        {
            "id": "video_tokenizer",
            "name": "Video tokenizer",
            "modality": "video",
            "task": "Tokenizer",
            "task_id": "tokenizer",
            "description": "Turns a clip into tokens and back, for the generators that write or fill in tokens.",
            "rank": 7,
            "package": video_tokenizer(),
        },
        {
            "id": "video_token_writer",
            "name": "Autoregressive video",
            "modality": "video",
            "task": "Video generation",
            "task_id": "token_autoregressive",
            "description": "Writes the tokens of a clip one after another, as a language model writes words.",
            "rank": 7,
            "package": video_token_writer(),
        },
        {
            "id": "masked_video_generator",
            "name": "Masked video generation",
            "modality": "video",
            "task": "Video generation",
            "task_id": "token_masked",
            "description": "Fills in the hidden tokens of a clip, many at a time, so a clip takes few passes.",
            "rank": 7,
            "package": masked_video_generator(),
        },
        {
            "id": "video_world_model",
            "name": "Video world model",
            "modality": "video",
            "task": "World model",
            "task_id": "token_autoregressive",
            "description": "Shows what happens next in a clip when you act: the first frames and actions in, frames out.",
            "rank": 7,
            "package": video_world_model(),
        },
    ]
