"""Starter graphs that read pictures with words: one that writes captions, one that answers questions by class."""

from __future__ import annotations

from typing import Any

from backend.core.engines.model_studio.templates_language import FFN, HEADS, SEQ_BLOCK, VOCAB, WIDTH, _Graph

CAPTION_IMAGE, CAPTION_PATCH = 64, 8  # the captioning template's picture side and patch side
ANSWERS = 10  # classes of answers to a question about a picture


def image_captioner() -> dict[str, Any]:
    """A picture's patches read by a Transformer encoder, and a causal decoder that writes what they show."""
    patches = (CAPTION_IMAGE // CAPTION_PATCH) ** 2
    g = _Graph(
        "image_captioner",
        f"Image to text: a {CAPTION_IMAGE} x {CAPTION_IMAGE} picture cut into {patches} patches with learned positions, two "
        "pre-norm encoder layers, and two causal decoder layers that look at the patches while they write the caption. The "
        "decoder's embedding and the output head share one weight. Train with the seq2seq program on records that hold a "
        "picture's file ('image') and its caption (target_field).",
        [
            {"name": "image", "type": {"dtype": "float32", "shape": ["B", 3, CAPTION_IMAGE, CAPTION_IMAGE]}},
            {"name": "target_in", "type": {"dtype": "int64", "shape": ["B", "T"]}},
        ],
        {
            "B": {"kind": "batch", "min": 1, "example": 8},
            "T": {"kind": "seq", "min": 1, "example": SEQ_BLOCK, "max": SEQ_BLOCK},
        },
    )
    layer = {"d_model": WIDTH, "nhead": HEADS, "dim_feedforward": FFN, "dropout": 0.0, "activation": "gelu"}
    cut = {"in_channels": 3, "embed_dim": WIDTH, "patch_size": CAPTION_PATCH}
    x = g.add("patches", "pack.vision.PatchEmbedding@1", cut, {"x": "$in:image"})
    x = g.add("patch_pos", "core.nn.PositionalEmbedding@1", {"max_len": patches, "dim": WIDTH}, {"x": x})
    for i in (1, 2):
        x = g.add(f"encoder{i}", "core.attn.TransformerEncoderLayer@1", {**layer, "norm_first": True}, {"x": x})
    memory = g.add("seen", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": x})
    embed = {"num_embeddings": VOCAB, "embedding_dim": WIDTH}
    y = g.add("embed", "core.nn.Embedding@1", embed, {"x": "$in:target_in"}, side=1)
    y = g.add("text_pos", "core.nn.PositionalEmbedding@1", {"max_len": SEQ_BLOCK, "dim": WIDTH}, {"x": y}, side=1)
    for i in (1, 2):
        params = {**layer, "norm_first": True, "causal": True, "cross_attention": True}
        y = g.add(f"decoder{i}", "core.attn.TransformerDecoderLayer@1", params, {"x": y, "memory": memory}, side=1)
    y = g.add("final_norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": y}, side=1)
    head = {"in_features": WIDTH, "out_features": VOCAB, "bias": False}
    return g.package({"logits": g.add("head", "core.nn.Linear@1", head, {"x": y}, side=1, shares="embed")})


def image_question_classifier() -> dict[str, Any]:
    """Two inputs: a small CNN over the image and a Transformer encoder over the question, joined to pick an answer."""
    g = _Graph(
        "image_question_classifier",
        "Image + question to an answer class (two inputs): a two-block CNN pooled to a vector, a token embedding and "
        "Transformer encoder layer averaged over the question, concatenated and classified. Train with the records "
        "program: map 'image' to the image-file field and 'question' to the text field (input_map).",
        [
            {"name": "image", "type": {"dtype": "float32", "shape": ["B", 3, 32, 32]}},
            {"name": "question", "type": {"dtype": "int64", "shape": ["B", "T"]}},
        ],
        {"B": {"kind": "batch", "min": 1, "example": 16}, "T": {"kind": "seq", "min": 1, "example": 32, "max": 32}},
    )
    x = "$in:image"
    channels = 3
    for i, width in ((1, 16), (2, 32)):
        conv = {"in_channels": channels, "out_channels": width, "kernel_size": 3, "padding": 1}
        x = g.add(f"conv{i}", "core.nn.Conv2d@1", conv, {"x": x})
        x = g.add(f"relu{i}", "core.act.ReLU@1", {}, {"x": x})
        x = g.add(f"pool{i}", "core.nn.MaxPool2d@1", {"kernel_size": 2}, {"x": x})
        channels = width
    x = g.add("gap", "core.nn.AdaptiveAvgPool2d@1", {"output_size": 1}, {"x": x})
    image = g.add("image_vec", "core.tensor.Flatten@1", {}, {"x": x})
    q = g.add(
        "q_embed", "core.nn.Embedding@1", {"num_embeddings": VOCAB, "embedding_dim": 32}, {"x": "$in:question"}, side=1
    )
    layer = {"d_model": 32, "nhead": 4, "dim_feedforward": 64, "dropout": 0.0}
    q = g.add("q_encoder", "core.attn.TransformerEncoderLayer@1", layer, {"x": q}, side=1)
    question = g.add("q_vec", "core.tensor.mean@1", {"dim": 1}, {"x": q}, side=1)
    x = g.add("join", "core.math.concat@1", {"dim": 1}, {"a": image, "b": question})
    x = g.add("fc", "core.nn.Linear@1", {"in_features": 64, "out_features": 64}, {"x": x})
    x = g.add("fc_relu", "core.act.ReLU@1", {}, {"x": x})
    logits = g.add("head", "core.nn.Linear@1", {"in_features": 64, "out_features": ANSWERS}, {"x": x})
    return g.package({"logits": logits})


def vision_templates() -> list[dict[str, Any]]:
    """Gallery entries (the fields of ``templates._templates``)."""
    return [
        {
            "id": "image_captioner",
            "name": "Image captioner",
            "modality": "image_text",
            "task": "Image captioning",
            "task_id": "image_captioning",
            "description": "Patches read by a Transformer encoder, and a decoder that writes what they show.",
            "package": image_captioner(),
        },
        {
            "id": "image_question_classifier",
            "name": "Image + question classifier",
            "modality": "vision",
            "task": "Visual question answering",
            "task_id": "visual_question_answering",
            "description": "Two inputs, an image and a question, to one of the answer classes.",
            "rank": 1,
            "package": image_question_classifier(),
        },
    ]
