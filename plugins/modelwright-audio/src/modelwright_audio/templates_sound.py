"""Starter graphs that make sound: diffusion Transformers over the patches of a log-mel spectrogram, on their own or from a
description. The diffusion and flow-matching programs train them; ``modalities/audio/sound.py`` turns the result into sound."""

from __future__ import annotations

from typing import Any

from backend.core.engines.model_studio.templates_language import HEADS, WIDTH, _Graph
from backend.core.engines.model_studio.templates_modern import DIT_DEPTH, DIT_FEATURES
from backend.core.engines.model_studio.templates_shared import INSTRUCTION, instruction_vector

MELS, FRAMES = 64, 128  # 1.27 seconds of 10 ms frames
PATCH = 8
ROWS, COLUMNS = MELS // PATCH, FRAMES // PATCH


def _sound_dit(name: str, description: str, described: bool = False) -> dict[str, Any]:
    shape = ["B", 1, MELS, FRAMES]
    inputs = [
        {"name": "x", "type": {"dtype": "float32", "shape": shape}},
        {"name": "t", "type": {"dtype": "float32", "shape": ["B"]}},
    ]
    symbols: dict[str, Any] = {"B": {"kind": "batch", "min": 1, "example": 8}}
    if described:
        inputs.append({"name": "instruction", "type": {"dtype": "int64", "shape": ["B", "L"]}})
        symbols["L"] = {"kind": "seq", "min": 1, "example": INSTRUCTION, "max": INSTRUCTION}
    g = _Graph(name, description, inputs, symbols)
    patches = {"in_channels": 1, "embed_dim": WIDTH, "patch_size": PATCH}
    x = g.add("patches", "pack.vision.PatchEmbedding@1", patches, {"x": "$in:x"})
    x = g.add("positions", "core.nn.PositionalEmbedding@1", {"max_len": ROWS * COLUMNS, "dim": WIDTH}, {"x": x})
    time = g.add("time", "pack.diffusion.TimestepEmbedding@1", {"dim": 128, "hidden": WIDTH}, {"t": "$in:t"}, side=1)
    if described:
        time = g.add("told", "core.math.add@1", {}, {"a": time, "b": instruction_vector(g)}, side=1)
    block = {"d_model": WIDTH, "num_heads": HEADS, "hidden": 4 * WIDTH}
    for i in range(1, DIT_DEPTH + 1):
        x = g.add(f"block{i}", "pack.diffusion.DiTBlock@1", block, {"x": x, "cond": time})
    x = g.add("norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH, "eps": 1e-6}, {"x": x})
    x = g.add("turn", "core.tensor.permute@1", {"dims": [0, 2, 1]}, {"x": x})
    x = g.add("lay_out", "core.tensor.reshape@1", {"shape": [WIDTH, ROWS, COLUMNS]}, {"x": x})
    grow = {"in_channels": WIDTH, "out_channels": DIT_FEATURES, "kernel_size": PATCH, "stride": PATCH}
    x = g.add("bands", "core.nn.ConvTranspose2d@1", grow, {"x": x})
    x = g.add("act", "core.act.SiLU@1", {}, {"x": x})
    blend = {"in_channels": DIT_FEATURES, "out_channels": 1, "kernel_size": 3, "padding": 1}
    return g.package({"prediction": g.add("blend", "core.nn.Conv2d@1", blend, {"x": x})})


def audio_dit() -> dict[str, Any]:
    return _sound_dit(
        "audio_dit",
        f"Audio diffusion Transformer (small): makes a log-mel spectrogram of {MELS} bands and {FRAMES} moments, 1.3 seconds "
        "of sound, which the platform turns into a WAV file. Train it with flow matching (velocity) or diffusion (noise) on "
        "a folder of WAV files.",
    )


def sound_effects() -> dict[str, Any]:
    return _sound_dit(
        "sound_effects",
        f"Sound effects from a description (small): the audio diffusion Transformer with a text of up to {INSTRUCTION} letters "
        "as a condition. Train it with flow matching on records with a WAV file and a text (input_map, target_field).",
        described=True,
    )


def audio_templates() -> list[dict[str, Any]]:
    """Gallery entries (the fields of ``templates._templates``)."""
    return [
        {
            "id": "audio_dit",
            "name": "Audio diffusion Transformer",
            "modality": "audio",
            "task": "Audio generation",
            "task_id": "flow_matching",
            "description": "Makes short sounds as spectrograms, which become WAV files you can play.",
            "rank": 6,
            "package": audio_dit(),
        },
        {
            "id": "sound_effects",
            "name": "Sound effects from a description",
            "modality": "audio",
            "task": "Audio generation",
            "task_id": "flow_matching",
            "description": "Makes the sound that a few words describe.",
            "rank": 6,
            "package": sound_effects(),
        },
    ]
