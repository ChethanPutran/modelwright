"""Starter graphs for several kinds of data at once: a picture tokenizer, writers and a filler over one sequence of
caption, picture, clip and sound tokens (programs of ``multimodal_programs``), and a flow-matching Transformer that
attends over a text and a picture together."""

from __future__ import annotations

from typing import Any

from backend.core.engines.ml.modalities.text.codec import ByteCodec
from backend.core.engines.model_studio.templates_language import HEADS, WIDTH, _Graph
from backend.core.engines.model_studio.templates_modern import DIT_DEPTH, DIT_FEATURES, DIT_IMAGE, DIT_PATCH
from backend.core.engines.model_studio.templates_speech import SOUND_TOKENS
from backend.core.engines.model_studio.templates_speech import TOKENS as SOUND_VOCAB
from backend.core.engines.model_studio.templates_tokens import CLIP_TOKENS, QUANT_CHANNELS, QUANT_LEVELS
from backend.core.engines.model_studio.templates_tokens import TOKENS as PICTURE_VOCAB
from backend.core.engines.model_studio.templates_video import VAE_WIDTH, VOCAB

TEXT = 40  # bytes of a caption or a description, with the end of text (TEXT_LENGTH of the programs)
BYTES = ByteCodec().vocab_size
PICTURE_TOKENS = (DIT_IMAGE // DIT_PATCH) ** 2
CAPTION_AND_PICTURE = BYTES + PICTURE_VOCAB + 2 + 1, (TEXT + 1) + (PICTURE_TOKENS + 1)  # vocabulary, length
SOUNDING_CLIP = BYTES + PICTURE_VOCAB + SOUND_VOCAB + 3 + 1, (TEXT + 1) + (CLIP_TOKENS + 1) + (SOUND_TOKENS + 1)
LAYER = {"d_model": WIDTH, "nhead": HEADS, "dim_feedforward": 4 * WIDTH, "dropout": 0.1, "activation": "gelu",
         "norm_first": True}  # fmt: skip
BATCH = {"B": {"kind": "batch", "min": 1, "example": 8}}


def _residual(g: _Graph, name: str, x: str) -> str:
    y = g.add(f"{name}_norm", "core.nn.GroupNorm@1", {"num_groups": 8, "num_channels": VAE_WIDTH}, {"x": x})
    y = g.add(f"{name}_act", "core.act.SiLU@1", {}, {"x": y})
    same = {"in_channels": VAE_WIDTH, "out_channels": VAE_WIDTH, "kernel_size": 3, "padding": 1}
    y = g.add(f"{name}_conv", "core.nn.Conv2d@1", same, {"x": y})
    return g.add(f"{name}_add", "core.math.add@1", {}, {"a": x, "b": y})


def picture_tokenizer() -> dict[str, Any]:
    g = _Graph(
        "picture_tokenizer",
        f"Picture tokenizer (small): a {DIT_IMAGE} x {DIT_IMAGE} picture becomes {PICTURE_TOKENS} tokens out of "
        f"{PICTURE_VOCAB}, one for every {DIT_PATCH} x {DIT_PATCH} square, and is rebuilt from them. Train it with the "
        "tokenizer program, then let a multimodal generator write pictures and captions.",
        [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 3, DIT_IMAGE, DIT_IMAGE]}}],
        BATCH,
    )
    square = {"kernel_size": DIT_PATCH, "stride": DIT_PATCH}
    x = g.add("squares", "core.nn.Conv2d@1", {"in_channels": 3, "out_channels": VAE_WIDTH, **square}, {"x": "$in:x"})
    x = _residual(g, "encode1", x)
    x = _residual(g, "encode2", x)
    narrow = {"in_channels": VAE_WIDTH, "out_channels": QUANT_CHANNELS, "kernel_size": 1}
    x = g.add("narrow", "core.nn.Conv2d@1", narrow, {"x": x})
    quantizer = {"channels": QUANT_CHANNELS, "levels": QUANT_LEVELS}
    x = g.add("quantize", "pack.quant.FiniteScalar@1", quantizer, {"x": x})
    widen = {"in_channels": QUANT_CHANNELS, "out_channels": VAE_WIDTH, "kernel_size": 3, "padding": 1}
    x = g.add("widen", "core.nn.Conv2d@1", widen, {"x": x})
    for i in (1, 2, 3):
        x = _residual(g, f"decode{i}", x)
    grow = {"in_channels": VAE_WIDTH, "out_channels": 32, **square}
    x = g.add("pixels", "core.nn.ConvTranspose2d@1", grow, {"x": x})
    x = g.add("act", "core.act.SiLU@1", {}, {"x": x})
    blend = {"in_channels": 32, "out_channels": 3, "kernel_size": 3, "padding": 1}
    return g.package({"recon": g.add("blend", "core.nn.Conv2d@1", blend, {"x": x}), "codes": "quantize:codes"})


def _sequence_model(name: str, description: str, vocab: int, length: int, causal: bool, layers: int) -> dict[str, Any]:
    """Transformer layers of our own over one sequence of tokens of every kind, up to a score for each token."""
    g = _Graph(
        name,
        description,
        [{"name": "tokens", "type": {"dtype": "int64", "shape": ["B", "T"]}}],
        {**BATCH, "T": {"kind": "seq", "min": 1, "example": length, "max": length}},
    )
    x = g.add("embed", "core.nn.Embedding@1", {"num_embeddings": vocab, "embedding_dim": WIDTH}, {"x": "$in:tokens"})
    x = g.add("places", "core.nn.PositionalEmbedding@1", {"max_len": length, "dim": WIDTH}, {"x": x})
    op = "core.attn.TransformerDecoderLayer@1" if causal else "core.attn.TransformerEncoderLayer@1"
    params = {**LAYER, "causal": True} if causal else LAYER
    for i in range(1, layers + 1):
        x = g.add(f"layer{i}", op, params, {"x": x})
    x = g.add("norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": x})
    return g.package(
        {"scores": g.add("head", "core.nn.Linear@1", {"in_features": WIDTH, "out_features": vocab}, {"x": x})}
    )


def unified_writer() -> dict[str, Any]:
    vocab, length = CAPTION_AND_PICTURE
    return _sequence_model(
        "unified_writer",
        f"Unified autoregressive model (small, after Chameleon): one causal Transformer writes a caption of up to {TEXT - 1} "
        f"letters and a picture's {PICTURE_TOKENS} tokens in one sequence, in either order, so it draws from text and "
        f"describes what it sees. Train the picture tokenizer first, then this with *Multimodal tokens, one by one* "
        "and parts=caption+image,order=random.",
        vocab,
        length,
        causal=True,
        layers=4,
    )


def multimodal_filler() -> dict[str, Any]:
    vocab, length = CAPTION_AND_PICTURE
    return _sequence_model(
        "multimodal_filler",
        f"Multimodal masked generator (small, after 4M): a Transformer that sees a caption and a picture's "
        f"{PICTURE_TOKENS} tokens at once fills in whatever is hidden, many tokens at a time: the picture from its "
        "caption, the caption from the picture, or parts of both. Train the picture tokenizer first, then this with "
        "*Multimodal tokens, by filling in* and parts=caption+image.",
        vocab,
        length,
        causal=False,
        layers=4,
    )


def joint_av_writer() -> dict[str, Any]:
    vocab, length = SOUNDING_CLIP
    return _sequence_model(
        "joint_av_writer",
        f"Joint audio and video (small): one causal Transformer writes a description, the {CLIP_TOKENS} tokens of a clip "
        f"and the {SOUND_TOKENS} tokens of its sound in one sequence, so what is heard fits what is seen. Train a video "
        "tokenizer and a sound tokenizer first, then this with *Multimodal tokens, one by one* and "
        "parts=description+clip+sound.",
        vocab,
        length,
        causal=True,
        layers=4,
    )


def unified_flow() -> dict[str, Any]:
    patches = PICTURE_TOKENS
    g = _Graph(
        "unified_flow",
        f"Unified diffusion Transformer (small, after MMDiT): the letters of a text and the {patches} patches of a noisy "
        f"{DIT_IMAGE} x {DIT_IMAGE} picture go through the same {DIT_DEPTH} DiT blocks as one sequence, so every patch "
        "attends to the words and the words to the picture. Train with flow matching on records of a picture and its "
        "text (target_field=image, input_map=text:caption).",
        [
            {"name": "x", "type": {"dtype": "float32", "shape": ["B", 3, DIT_IMAGE, DIT_IMAGE]}},
            {"name": "t", "type": {"dtype": "float32", "shape": ["B"]}},
            {"name": "text", "type": {"dtype": "int64", "shape": ["B", "L"]}},
        ],
        {**BATCH, "L": {"kind": "seq", "min": 1, "example": TEXT, "max": TEXT}},
    )
    patch = {"in_channels": 3, "embed_dim": WIDTH, "patch_size": DIT_PATCH}
    x = g.add("patches", "pack.vision.PatchEmbedding@1", patch, {"x": "$in:x"})
    x = g.add("positions", "core.nn.PositionalEmbedding@1", {"max_len": patches, "dim": WIDTH}, {"x": x})
    words = g.add(
        "letters", "core.nn.Embedding@1", {"num_embeddings": VOCAB, "embedding_dim": WIDTH}, {"x": "$in:text"}, side=1
    )
    words = g.add("order", "core.nn.PositionalEmbedding@1", {"max_len": TEXT, "dim": WIDTH}, {"x": words}, side=1)
    x = g.add("together", "core.math.concat@1", {"dim": 1}, {"a": words, "b": x})
    time = g.add("time", "pack.diffusion.TimestepEmbedding@1", {"dim": 128, "hidden": WIDTH}, {"t": "$in:t"}, side=1)
    block = {"d_model": WIDTH, "num_heads": HEADS, "hidden": 4 * WIDTH}
    for i in range(1, DIT_DEPTH + 1):
        x = g.add(f"block{i}", "pack.diffusion.DiTBlock@1", block, {"x": x, "cond": time})
    x = g.add("picture_part", "core.tensor.narrow@1", {"dim": 1, "start": TEXT, "length": patches}, {"x": x})
    x = g.add("norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH, "eps": 1e-6}, {"x": x})
    pixels = {"dim": WIDTH, "channels": DIT_FEATURES, "patch_size": DIT_PATCH, "image_size": DIT_IMAGE}
    x = g.add("pixels", "pack.vision.Unpatchify@1", pixels, {"x": x})
    x = g.add("act", "core.act.SiLU@1", {}, {"x": x})
    blend = {"in_channels": DIT_FEATURES, "out_channels": 3, "kernel_size": 3, "padding": 1}
    return g.package({"velocity": g.add("blend", "core.nn.Conv2d@1", blend, {"x": x})})


def multimodal_templates() -> list[dict[str, Any]]:
    """Gallery entries (the fields of ``templates._templates``)."""
    both = {"modality": "multimodal", "rank": 7}
    return [
        {"id": "picture_tokenizer", "name": "Picture tokenizer", **both, "task": "Tokenizer", "task_id": "tokenizer",
         "description": "Turns pictures into tokens and back.", "package": picture_tokenizer()},
        {"id": "unified_writer", "name": "Unified autoregressive", **both, "task": "Text and pictures",
         "task_id": "multimodal_autoregressive", "description": "Writes captions and pictures in one sequence.",
         "package": unified_writer()},
        {"id": "unified_flow", "name": "Unified diffusion", **both, "task": "Text to picture",
         "task_id": "flow_matching", "description": "Draws from a text, attending to words and patches together.",
         "package": unified_flow()},
        {"id": "joint_av_writer", "name": "Joint audio and video", **both, "task": "Video with sound",
         "task_id": "multimodal_autoregressive", "description": "Writes a clip and its sound together.",
         "package": joint_av_writer()},
        {"id": "multimodal_filler", "name": "Multimodal masked generator", **both, "task": "Any to any",
         "task_id": "multimodal_masked", "description": "Fills in any hidden part: picture, caption or both.",
         "package": multimodal_filler()},
    ]  # fmt: skip
