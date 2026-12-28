"""Starter graphs that tell clips apart: a small 3D CNN and a Transformer over cubes of space and time."""

from __future__ import annotations

from typing import Any

from backend.core.engines.model_studio.templates import _chain


def clip_templates() -> list[dict[str, Any]]:
    """Gallery entries (the fields of ``templates._templates``)."""
    c3d = _chain(
        "small_3d_cnn",
        [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 3, "T", "H", "W"]}}],
        "logits",
        [
            ("conv1", "core.nn.Conv3d@1", {"in_channels": 3, "out_channels": 16, "padding": 1, "padding_time": 1}),
            ("bn1", "core.nn.BatchNorm3d@1", {"num_features": 16}),
            ("act1", "core.act.ReLU@1", {}),
            ("pool1", "core.nn.MaxPool3d@1", {"kernel_size": 2, "kernel_size_time": 1}),
            ("conv2", "core.nn.Conv3d@1", {"in_channels": 16, "out_channels": 32, "padding": 1, "padding_time": 1}),
            ("bn2", "core.nn.BatchNorm3d@1", {"num_features": 32}),
            ("act2", "core.act.ReLU@1", {}),
            ("gap", "core.nn.AdaptiveAvgPool3d@1", {}),
            ("flatten", "core.tensor.Flatten@1", {}),
            ("head", "core.nn.Linear@1", {"in_features": 32, "out_features": 2}),
        ],
        symbols={
            "B": {"kind": "batch", "min": 1, "example": 4},
            "T": {"kind": "seq", "min": 1, "example": 8},
            "H": {"kind": "spatial", "min": 2, "example": 32},
            "W": {"kind": "spatial", "min": 2, "example": 32},
        },
        doc="Two 3D convolutions over frames and space, global pooling and a linear classifier: sees motion.",
    )
    layer = {
        "d_model": 96,
        "nhead": 4,
        "dim_feedforward": 192,
        "dropout": 0.0,
        "activation": "gelu",
        "norm_first": True,
    }
    cube = {"kernel_size": 8, "stride": 8, "kernel_size_time": 2, "stride_time": 2}
    video_transformer = _chain(
        "video_transformer",
        [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 3, 8, 32, 32]}}],
        "logits",
        [
            ("cubes", "core.nn.Conv3d@1", {"in_channels": 3, "out_channels": 96, **cube}),
            ("line_up", "core.tensor.Flatten@1", {"start_dim": 2}),
            ("tokens", "core.tensor.permute@1", {"dims": [0, 2, 1]}),
            ("position", "core.nn.PositionalEmbedding@1", {"max_len": 64, "dim": 96}),
            ("block1", "core.attn.TransformerEncoderLayer@1", layer),
            ("block2", "core.attn.TransformerEncoderLayer@1", layer),
            ("norm", "core.nn.LayerNorm@1", {"normalized_shape": 96}),
            ("average", "core.tensor.mean@1", {"dim": 1}),
            ("head", "core.nn.Linear@1", {"in_features": 96, "out_features": 2}),
        ],
        symbols={"B": {"kind": "batch", "min": 1, "example": 4}},
        doc="A small video Transformer (ViViT style): 8 frames of 32 x 32 pixels are cut into 64 cubes of 2 frames by 8 x 8 "
        "pixels, each with a learned position in space and time, and every cube attends to every other one.",
    )
    return [
        {
            "id": "small_3d_cnn",
            "name": "Small 3D CNN",
            "task": "Video classification",
            "modality": "video",
            "task_id": "classification",
            "description": "3D convolutions over clips of frames (featurize video first), for classes told apart by motion.",
            "rank": 1,
            "package": c3d,
        },
        {
            "id": "video_transformer",
            "name": "Video Transformer",
            "task": "Video classification",
            "modality": "video",
            "task_id": "classification",
            "description": "Clips cut into small cubes of space and time that attend to each other (8 frames of 32 x 32).",
            "rank": 2,
            "package": video_transformer,
        },
    ]
