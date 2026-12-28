"""What a generator is told besides the noise and the time: a source picture or clip, an instruction, a label, numbers.

Every graph input that is neither the sample nor the time is a condition. Two ways to feed them:

- **records** (JSONL, CSV or a manifest beside its files): ``target_field`` holds what to make and each condition reads
  the field of its own name, or the one ``input_map`` gives, with the encodings of the ``records`` program;
- **degrade=<n>** on a folder of pictures or videos: the one condition is a poor copy of the sample itself, ``n`` times
  smaller and enlarged again, with a little noise. The generator learns to restore it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from backend.core.engines.ml.modalities.audio.modality import WAV_SUFFIX
from backend.core.engines.ml.modalities.data import DataError
from backend.core.engines.ml.modalities.text.codec import CodecError, TokenCodec, load_codec
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.runtime.graph_runtime import CLIP, IMAGE, SOUND, VALUES, GraphInputError
from backend.core.engines.ml.runtime.records import CorpusError, image_opener, load_records
from backend.core.engines.model_studio.records_program import describe_inputs, parse_input_map
from backend.core.engines.model_studio.shapes import INTEGRAL
from backend.core.engines.model_studio.validator import GRAPH_IN, Analysis

DEFAULT_TARGET = "target"
PIXELS = (IMAGE, CLIP)  # read as [0, 1]
SHOWN = (*PIXELS, SOUND)
IMAGE_AXES, CLIP_AXES = 3, 4  # [C, H, W], [C, T, H, W]
DEGRADE_NOISE = 0.05  # of the pixel range [-1, 1]
SMALLEST = 2  # picture sides of a degraded copy
LOWEST_ERROR = 1e-10


@dataclass
class Conditions:
    """The conditions of every row, in the order of the graph's inputs."""

    names: list[str]
    tensors: list[torch.Tensor]
    inputs: list[dict[str, Any]] = field(default_factory=list)  # how a field becomes the tensor (``spec.inputs``)
    codec: TokenCodec | None = None
    degrade: int = 0
    sample_encoding: str = VALUES  # how the samples themselves were read

    @property
    def picture(self) -> int | None:
        """Which condition is a picture or a clip, if one is: the source that the result is compared with."""
        if self.degrade:
            return 0
        return next((i for i, entry in enumerate(self.inputs) if entry["encoding"] in SHOWN), None)


def degraded(x: np.ndarray, factor: int, seed: int) -> torch.Tensor:
    """A poor copy of ``[N, C, (T,) H, W]`` pixels: averaged over ``factor`` x ``factor`` squares, with noise."""
    side = x.shape[-1]
    if factor < 2 or side % factor or x.shape[-2] % factor or side // factor < SMALLEST:  # noqa: PLR2004
        raise DataError(f"degrade={factor} does not divide pictures of {x.shape[-2]} x {side} pixels; use 2 or 4")
    flat = torch.from_numpy(x).reshape(-1, 1, *x.shape[-2:])
    small = nn.functional.avg_pool2d(flat, factor)
    large = nn.functional.interpolate(small, scale_factor=factor, mode="nearest").reshape(x.shape)
    noise = torch.randn(large.shape, generator=torch.Generator().manual_seed(seed))
    return (large + DEGRADE_NOISE * noise).clamp(-1, 1)


def read_conditions(
    a: Analysis,
    sample_input: str,
    time_input: str,
    names: list[str],
    dataset: str,
    options: dict[str, Any],
    pixel_shape: list[int] | None = None,
) -> tuple[np.ndarray, Conditions]:
    """The samples to learn, scaled to [-1, 1] when they are pixels, and their conditions, from records.
    ``pixel_shape`` is the size of a sample when the graph takes its tokens instead."""
    target = str(options.get("target_field") or DEFAULT_TARGET)
    try:
        records = load_records(dataset)
        if not records:
            raise DataError(f"No records found in {dataset}")
        if target not in records[0]:
            fields = ", ".join(sorted(records[0])[:12])
            raise DataError(f"The records have no field '{target}' to generate; set target_field (fields: {fields})")
        reads_text = any(a.types[(GRAPH_IN, name)].dtype in INTEGRAL for name in names)
        codec = load_codec(str(options.get("tokenizer_path") or "")) if reads_text else None
        input_map = {**parse_input_map(options.get("input_map")), sample_input: target}
        skip = (time_input,)
        if pixel_shape:
            skip = (sample_input,)
            del input_map[sample_input]
        entries = {e["name"]: e for e in describe_inputs(a, input_map, records[0], codec, skip=skip)}
        if pixel_shape:
            encoding = {IMAGE_AXES: IMAGE, CLIP_AXES: CLIP}.get(len(pixel_shape), VALUES)
            if str(records[0][target]).lower().endswith(WAV_SUFFIX):
                encoding = SOUND
            entry = {"name": sample_input, "field": target, "dtype": "float32", "shape": pixel_shape}
            entries[sample_input] = {**entry, "encoding": encoding}
        opener = image_opener(dataset)
        arrays = {
            name: graph_runtime.field_array([r.get(e["field"]) for r in records], e, codec, opener)
            for name, e in entries.items()
        }
    except (GraphInputError, CorpusError, CodecError, OSError) as exc:
        raise DataError(str(exc)) from exc
    for name, entry in entries.items():
        if entry["encoding"] in PIXELS:
            arrays[name] = arrays[name] * 2.0 - 1.0
    tensors = [torch.from_numpy(arrays[name]) for name in names]
    read = Conditions(names, tensors, [entries[name] for name in names], codec)
    read.sample_encoding = entries[sample_input]["encoding"]
    return arrays[sample_input], read


class Conditioned(nn.Module):
    """``model`` as a function of the sample and the time alone, with its conditions filled in."""

    def __init__(
        self, model: nn.Module, order: list[str], sample: str, time: str, given: dict[str, torch.Tensor]
    ) -> None:
        super().__init__()
        self.model, self.order, self.sample, self.time, self.given = model, order, sample, time, given

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        values = {**self.given, self.sample: x, self.time: t}
        out: torch.Tensor = self.model(*(values[name] for name in self.order))
        return out


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Peak signal-to-noise ratio in decibels between pictures in [-1, 1]; higher is closer."""
    error = float(((a.clamp(-1, 1) - b) ** 2).mean())
    return round(10 * float(np.log10(4.0 / max(error, LOWEST_ERROR))), 2)


def dataset_folder(path: str) -> Path:
    folder = Path(path)
    if not folder.is_dir():
        raise DataError("degrade makes the sources from a folder of pictures or videos")
    return folder
