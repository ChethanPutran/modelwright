"""The starter graph that answers questions about a clip."""

from __future__ import annotations

from typing import Any

from backend.core.engines.model_studio.templates_language import FFN, HEADS, VOCAB, WIDTH, _Graph

CLIP_FRAMES, CLIP_SIDE, QUESTION, ANSWER = 8, 48, 32, 24  # frames, pixels, letters


def video_question_answerer() -> dict[str, Any]:
    """A clip cut into cubes and a question's letters, read together; a causal decoder writes the answer."""
    frames, side, patch, seconds = CLIP_FRAMES, CLIP_SIDE, 8, 2
    cubes = (frames // seconds) * (side // patch) ** 2
    g = _Graph(
        "video_question_answerer",
        f"Answers questions about a clip: {frames} frames of {side} x {side} pixels are cut into {cubes} cubes of "
        f"{seconds} frames, a question into its letters, and two pre-norm encoder layers read both in one row. Two causal "
        "decoder layers look back at them while they write the answer. Train with the seq2seq program on records that "
        "hold a video file ('video'), a 'question' and the answer (target_field).",
        [
            {"name": "video", "type": {"dtype": "float32", "shape": ["B", 3, frames, side, side]}},
            {"name": "question", "type": {"dtype": "int64", "shape": ["B", "Q"]}},
            {"name": "target_in", "type": {"dtype": "int64", "shape": ["B", "T"]}},
        ],
        {
            "B": {"kind": "batch", "min": 1, "example": 8},
            "Q": {"kind": "seq", "min": 1, "example": QUESTION, "max": QUESTION},
            "T": {"kind": "seq", "min": 1, "example": ANSWER, "max": ANSWER},
        },
    )
    layer = {"d_model": WIDTH, "nhead": HEADS, "dim_feedforward": FFN, "dropout": 0.0, "activation": "gelu"}
    embed = {"num_embeddings": VOCAB, "embedding_dim": WIDTH}
    cut = {"kernel_size": patch, "stride": patch, "kernel_size_time": seconds, "stride_time": seconds}
    x = g.add("cubes", "core.nn.Conv3d@1", {"in_channels": 3, "out_channels": WIDTH, **cut}, {"x": "$in:video"})
    x = g.add("line_up", "core.tensor.Flatten@1", {"start_dim": 2}, {"x": x})
    x = g.add("tokens", "core.tensor.permute@1", {"dims": [0, 2, 1]}, {"x": x})
    x = g.add("cube_pos", "core.nn.PositionalEmbedding@1", {"max_len": cubes, "dim": WIDTH}, {"x": x})
    q = g.add("ask", "core.nn.Embedding@1", embed, {"x": "$in:question"}, side=1)
    q = g.add("ask_pos", "core.nn.PositionalEmbedding@1", {"max_len": QUESTION, "dim": WIDTH}, {"x": q}, side=1)
    x = g.add("both", "core.math.concat@1", {"dim": 1}, {"a": x, "b": q})
    for i in (1, 2):
        x = g.add(f"encoder{i}", "core.attn.TransformerEncoderLayer@1", {**layer, "norm_first": True}, {"x": x})
    memory = g.add("seen", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": x})
    y = g.add("embed", "core.nn.Embedding@1", embed, {"x": "$in:target_in"}, side=2)
    y = g.add("text_pos", "core.nn.PositionalEmbedding@1", {"max_len": ANSWER, "dim": WIDTH}, {"x": y}, side=2)
    for i in (1, 2):
        params = {**layer, "norm_first": True, "causal": True, "cross_attention": True}
        y = g.add(f"decoder{i}", "core.attn.TransformerDecoderLayer@1", params, {"x": y, "memory": memory}, side=2)
    y = g.add("final_norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": y}, side=2)
    head = {"in_features": WIDTH, "out_features": VOCAB, "bias": False}
    return g.package({"logits": g.add("head", "core.nn.Linear@1", head, {"x": y}, side=2, shares="embed")})


def question_templates() -> list[dict[str, Any]]:
    """Gallery entries (the fields of ``templates._templates``)."""
    return [
        {
            "id": "video_question_answerer",
            "name": "Video question answerer",
            "modality": "video_text",
            "task": "Video question answering",
            "task_id": "seq2seq",
            "description": "A clip and a question in, a written answer out.",
            "package": video_question_answerer(),
        },
    ]
