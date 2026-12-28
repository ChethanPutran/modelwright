"""Starter graphs that make video: diffusion Transformers over the cubes of a clip (plain, looped, in a latent space, from
a source clip and an instruction) and the video autoencoder. The diffusion and flow-matching programs train them all but
the autoencoder, which the VAE program trains."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

from backend.core.engines.model_studio.templates_language import HEADS, WIDTH, _Graph
from backend.core.engines.model_studio.templates_modern import DIT_DEPTH, DIT_FEATURES, DIT_IMAGE, DIT_PATCH

CLIP_FRAMES, CUBE_FRAMES = 8, 2
INSTRUCTION = 32  # letters
VOCAB = 260  # bytes and the special ids of the byte codec
VAE_WIDTH = 96  # channels inside the video autoencoder


class ClipSize(NamedTuple):
    """A clip and the cubes a Transformer cuts it into."""

    channels: int
    frames: int
    side: int
    patch: int
    cube_frames: int


CLIP = ClipSize(3, CLIP_FRAMES, DIT_IMAGE, DIT_PATCH, CUBE_FRAMES)
CODE = ClipSize(8, CLIP_FRAMES // CUBE_FRAMES, DIT_IMAGE // DIT_PATCH, 2, 1)  # the video autoencoder's


Blocks = Callable[[_Graph, str, str], str]  # (graph, tokens, time) -> tokens


def _dit_blocks(g: _Graph, x: str, time: str) -> str:
    block = {"d_model": WIDTH, "num_heads": HEADS, "hidden": 4 * WIDTH}
    for i in range(1, DIT_DEPTH + 1):
        x = g.add(f"block{i}", "pack.diffusion.DiTBlock@1", block, {"x": x, "cond": time})
    return x


def _looped_blocks(g: _Graph, x: str, time: str) -> str:
    params = {"d_model": WIDTH, "num_heads": HEADS, "hidden": 4 * WIDTH, "layers": 1, "loops": DIT_DEPTH}
    return g.add("loop", "pack.diffusion.LoopedDiT@1", params, {"x": x, "cond": time})


def _clip_dit(
    name: str, description: str, size: ClipSize, blocks: Blocks, source: bool = False, instruction: bool = False
) -> tuple[_Graph, str]:
    """A Transformer over the cubes of a noisy clip, up to its last tokens. With ``source`` it also sees a clip to start
    from, laid over the noisy one as further channels; with ``instruction`` a text, averaged into the time vector."""
    shape = ["B", size.channels, size.frames, size.side, size.side]
    inputs = [
        {"name": "x", "type": {"dtype": "float32", "shape": shape}},
        {"name": "t", "type": {"dtype": "float32", "shape": ["B"]}},
    ]
    symbols: dict[str, Any] = {"B": {"kind": "batch", "min": 1, "example": 8}}
    if source:
        inputs.append({"name": "source", "type": {"dtype": "float32", "shape": shape}})
    if instruction:
        inputs.append({"name": "instruction", "type": {"dtype": "int64", "shape": ["B", "L"]}})
        symbols["L"] = {"kind": "seq", "min": 1, "example": INSTRUCTION, "max": INSTRUCTION}
    g = _Graph(name, description, inputs, symbols)
    x = "$in:x"
    if source:
        x = g.add("with_source", "core.math.concat@1", {"dim": 1}, {"a": x, "b": "$in:source"})
        size = size._replace(channels=2 * size.channels)
    x = _cube_tokens(g, x, size, WIDTH)
    tokens = (size.frames // size.cube_frames) * (size.side // size.patch) ** 2
    x = g.add("positions", "core.nn.PositionalEmbedding@1", {"max_len": tokens, "dim": WIDTH}, {"x": x})
    time = g.add("time", "pack.diffusion.TimestepEmbedding@1", {"dim": 128, "hidden": WIDTH}, {"t": "$in:t"}, side=1)
    if instruction:
        time = g.add("told", "core.math.add@1", {}, {"a": time, "b": _instruction(g)}, side=1)
    x = blocks(g, x, time)
    x = g.add("norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH, "eps": 1e-6}, {"x": x})
    return g, x


def _instruction(g: _Graph) -> str:
    """The instruction as one vector: its letters, read by one encoder layer and averaged."""
    embed = {"num_embeddings": VOCAB, "embedding_dim": WIDTH}
    y = g.add("letters", "core.nn.Embedding@1", embed, {"x": "$in:instruction"}, side=2)
    y = g.add("letter_pos", "core.nn.PositionalEmbedding@1", {"max_len": INSTRUCTION, "dim": WIDTH}, {"x": y}, side=2)
    layer = {"d_model": WIDTH, "nhead": HEADS, "dim_feedforward": 4 * WIDTH, "dropout": 0.0, "activation": "gelu"}
    y = g.add("read", "core.attn.TransformerEncoderLayer@1", {**layer, "norm_first": True}, {"x": y}, side=2)
    return g.add("meaning", "core.tensor.mean@1", {"dim": 1}, {"x": y}, side=2)


def _cube_tokens(g: _Graph, x: str, size: ClipSize, width: int) -> str:
    cube = {"kernel_size": size.patch, "stride": size.patch}
    cube |= {"kernel_size_time": size.cube_frames, "stride_time": size.cube_frames}
    x = g.add("cubes", "core.nn.Conv3d@1", {"in_channels": size.channels, "out_channels": width, **cube}, {"x": x})
    x = g.add("line_up", "core.tensor.Flatten@1", {"start_dim": 2}, {"x": x})
    return g.add("tokens", "core.tensor.permute@1", {"dims": [0, 2, 1]}, {"x": x})


def _clip_from_tokens(g: _Graph, x: str, size: ClipSize, width: int, channels: int) -> str:
    shape = {"image_size": size.side, "frames": size.frames, "patch_size": size.patch, "patch_frames": size.cube_frames}
    return g.add("pixels", "pack.vision.UnpatchifyClip@1", {"dim": width, "channels": channels, **shape}, {"x": x})


def _blended(g: _Graph, x: str) -> str:
    """As in tiny_dit: blends the borders of the cubes, here in space and in time."""
    x = g.add("act", "core.act.SiLU@1", {}, {"x": x})
    return g.add("blend", "core.nn.Conv3d@1", _same_size(DIT_FEATURES, 3), {"x": x})


def _same_size(inside: int, outside: int) -> dict[str, int]:
    sizes = {"kernel_size": 3, "padding": 1, "kernel_size_time": 3, "padding_time": 1}
    return {"in_channels": inside, "out_channels": outside, **sizes}


def video_dit() -> dict[str, Any]:
    g, x = _clip_dit(
        "video_dit",
        f"Video diffusion Transformer (small): a noisy clip of {CLIP_FRAMES} frames of {DIT_IMAGE} x {DIT_IMAGE} pixels is "
        f"cut into cubes of {CUBE_FRAMES} frames by {DIT_PATCH} x {DIT_PATCH} pixels. Every cube attends to every other one "
        "in space and time, so the frames fit together. Train it with flow matching (velocity) or diffusion (noise).",
        CLIP,
        _dit_blocks,
    )
    return g.package({"prediction": _blended(g, _clip_from_tokens(g, x, CLIP, WIDTH, DIT_FEATURES))})


def looped_video_dit() -> dict[str, Any]:
    g, x = _clip_dit(
        "looped_video_dit",
        f"Looped video generator (small): one Transformer block runs {DIT_DEPTH} times over the cubes of a noisy clip, so it "
        f"works as deep as the video diffusion Transformer with about a quarter of its weights. Change loops to trade time "
        "for depth. Train it with flow matching (velocity) or diffusion (noise).",
        CLIP,
        _looped_blocks,
    )
    return g.package({"prediction": _blended(g, _clip_from_tokens(g, x, CLIP, WIDTH, DIT_FEATURES))})


def video_vae() -> dict[str, Any]:
    g = _Graph(
        "video_vae",
        f"Video autoencoder (small): a clip of {CLIP_FRAMES} frames of {DIT_IMAGE} x {DIT_IMAGE} pixels becomes a code of "
        f"{CODE.channels} x {CODE.frames} x {CODE.side} x {CODE.side} numbers, a twelfth of the clip, and is rebuilt from "
        "it. Train it with the VAE program and a small beta such as 0.01, then let a latent generator work on its codes.",
        [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 3, CLIP_FRAMES, DIT_IMAGE, DIT_IMAGE]}}],
        {"B": {"kind": "batch", "min": 1, "example": 8}},
    )
    cube = {"kernel_size": DIT_PATCH, "stride": DIT_PATCH, "kernel_size_time": CUBE_FRAMES, "stride_time": CUBE_FRAMES}
    x = g.add("cubes", "core.nn.Conv3d@1", {"in_channels": 3, "out_channels": VAE_WIDTH, **cube}, {"x": "$in:x"})
    x = _conv_residual(g, "encode", x)
    head = {"in_channels": VAE_WIDTH, "out_channels": CODE.channels, "kernel_size": 1, "kernel_size_time": 1}
    mu = g.add("mean", "core.nn.Conv3d@1", head, {"x": x})
    logvar = g.add("spread", "core.nn.Conv3d@1", head, {"x": x}, side=1)
    x = g.add("sample", "pack.vae.Reparameterize@1", {}, {"mu": mu, "logvar": logvar})
    x = g.add("widen", "core.nn.Conv3d@1", _same_size(CODE.channels, VAE_WIDTH), {"x": x})
    x = _conv_residual(g, "decode1", x)
    x = _conv_residual(g, "decode2", x)
    x = g.add("line_up", "core.tensor.Flatten@1", {"start_dim": 2}, {"x": x})
    x = g.add("tokens", "core.tensor.permute@1", {"dims": [0, 2, 1]}, {"x": x})
    recon = _blended(g, _clip_from_tokens(g, x, CLIP, VAE_WIDTH, DIT_FEATURES))
    return g.package({"recon": recon, "mu": mu, "logvar": logvar})


def _conv_residual(g: _Graph, name: str, x: str) -> str:
    y = g.add(f"{name}_norm", "core.nn.GroupNorm@1", {"num_groups": 8, "num_channels": VAE_WIDTH}, {"x": x})
    y = g.add(f"{name}_act", "core.act.SiLU@1", {}, {"x": y})
    y = g.add(f"{name}_conv", "core.nn.Conv3d@1", _same_size(VAE_WIDTH, VAE_WIDTH), {"x": y})
    return g.add(f"{name}_add", "core.math.add@1", {}, {"a": x, "b": y})


def latent_video_dit() -> dict[str, Any]:
    g, x = _clip_dit(
        "latent_video_dit",
        "Video latent diffusion (small): a Transformer that makes the codes of the video autoencoder instead of pixels. It "
        "looks at 64 cubes instead of 256, so it learns several times faster; the autoencoder turns the codes into "
        "clips. Train the autoencoder first, then this with flow matching and *Generate in a latent space*.",
        CODE,
        _dit_blocks,
    )
    return g.package({"prediction": _clip_from_tokens(g, x, CODE, WIDTH, CODE.channels)})


def video_enhancer() -> dict[str, Any]:
    g, x = _clip_dit(
        "video_enhancer",
        f"Video enhancement (small): sees a poor copy of a clip beside the noise and makes the sharp clip of {CLIP_FRAMES} "
        f"frames of {DIT_IMAGE} x {DIT_IMAGE} pixels. Train it with flow matching and the program setting degrade=4, which "
        "makes the poor copies from your clips.",
        CLIP,
        _dit_blocks,
        source=True,
    )
    return g.package({"prediction": _blended(g, _clip_from_tokens(g, x, CLIP, WIDTH, DIT_FEATURES))})


def video_editor() -> dict[str, Any]:
    g, x = _clip_dit(
        "video_editor",
        "Video editing by instruction (small): sees a clip and a sentence that says what to change, and makes the changed "
        "clip. Train it with flow matching on records with a source clip, an instruction and the wanted clip "
        "(input_map, target_field).",
        CLIP,
        _dit_blocks,
        source=True,
        instruction=True,
    )
    return g.package({"prediction": _blended(g, _clip_from_tokens(g, x, CLIP, WIDTH, DIT_FEATURES))})


def video_templates() -> list[dict[str, Any]]:
    """Gallery entries (the fields of ``templates._templates``)."""
    return [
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
        {
            "id": "looped_video_dit",
            "name": "Looped video generator",
            "modality": "video",
            "task": "Video generation",
            "task_id": "flow_matching",
            "description": f"One Transformer block applied {DIT_DEPTH} times: the depth of four with a quarter of the weights.",
            "rank": 5,
            "package": looped_video_dit(),
        },
        {
            "id": "video_vae",
            "name": "Video autoencoder (VAE)",
            "modality": "video",
            "task": "Video compression",
            "task_id": "vae",
            "description": "Squeezes a clip into a code of a twelfth of its size and rebuilds it; the first step of latent diffusion.",
            "rank": 4,
            "package": video_vae(),
        },
        {
            "id": "latent_video_dit",
            "name": "Video latent diffusion",
            "modality": "video",
            "task": "Video generation",
            "task_id": "flow_matching",
            "description": "Generates the codes of the video autoencoder instead of pixels, several times faster.",
            "rank": 4,
            "package": latent_video_dit(),
        },
        {
            "id": "video_enhancer",
            "name": "Video enhancement",
            "modality": "video",
            "task": "Video enhancement",
            "task_id": "flow_matching",
            "description": "Makes a sharp clip from a small, noisy copy of it.",
            "rank": 6,
            "package": video_enhancer(),
        },
        {
            "id": "video_editor",
            "name": "Video editing by instruction",
            "modality": "video",
            "task": "Video editing",
            "task_id": "flow_matching",
            "description": "Changes a clip as a sentence says, and keeps the rest.",
            "rank": 6,
            "package": video_editor(),
        },
    ]
