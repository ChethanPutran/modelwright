"""Pictures a generative model makes while it trains: one grid per preview, kept next to the model: a PNG,
or for clips a looping WebP animation.

A training loop asks ``PreviewClock`` when a preview is due and gives ``save_pictures`` the samples; the run page lists
them with ``list_pictures``. Every preview starts from the same noise, so the grids show one set of pictures getting
better rather than different ones.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PICTURE_FOLDER = "pictures"
PICTURE_COUNT = 16  # pictures in one grid
PREVIEWS = 5  # previews spread over a training run, the last one of the finished model
CELL_PIXELS = 64  # small pictures are enlarged to at least this, without smoothing
GAP = 2
GAP_SHADE = 255
IMAGE_RANK = 4  # [N, C, H, W]
CLIP_RANK = 5  # [N, C, T, H, W]
SOUND_COUNT, SOUND_COLUMNS = 8, 4  # sounds are heard one after another
CLIP_COLUMNS = 4  # moving pictures are easier to follow when they are larger
FRAME_MS = 150
CHANNELS = (1, 3)

_NAME = re.compile(r"^step-(\d+)\.(?:png|webp)$")
_SOUND_NAME = re.compile(r"^step-(\d+)\.wav$")


class PreviewClock:
    """Says when a preview is due: ``PREVIEWS`` times over ``total_steps``, the last one left to the end of training."""

    def __init__(self, total_steps: int, start: int = 0) -> None:
        self.every = max(1, math.ceil(total_steps / PREVIEWS))
        self.total = total_steps
        self.next = (start // self.every + 1) * self.every

    def due(self, step: int) -> bool:
        if step < self.next or step >= self.total:
            return False
        self.next = (step // self.every + 1) * self.every
        return True


def is_picture_shape(shape: list[int]) -> bool:
    """Whether one sample of this shape ([C, H, W], or [C, T, H, W] for a clip) can be shown."""
    return len(shape) + 1 in (IMAGE_RANK, CLIP_RANK) and shape[0] in CHANNELS


def _grid(samples: torch.Tensor, columns: int) -> Image.Image:
    pixels = torch.nan_to_num((samples.detach().float().cpu() + 1) / 2).clamp(0, 1)
    cells = (pixels.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
    n, height, width, channels = cells.shape
    scale = max(1, math.ceil(CELL_PIXELS / max(height, width)))
    cells = cells.repeat(scale, axis=1).repeat(scale, axis=2)
    height, width = height * scale, width * scale
    rows = math.ceil(n / columns)
    sheet = np.full((rows * (height + GAP) - GAP, columns * (width + GAP) - GAP, channels), GAP_SHADE, dtype=np.uint8)
    for i, cell in enumerate(cells):
        top, left = (i // columns) * (height + GAP), (i % columns) * (width + GAP)
        sheet[top : top + height, left : left + width] = cell
    return Image.fromarray(sheet[:, :, 0] if channels == 1 else sheet)


def save_preview(samples: torch.Tensor, model_dir: Path, step: int, sound: bool = False) -> None:
    """The preview of ``step``: pictures or clips, or for ``sound`` a WAV file and the spectrograms of what it plays."""
    if not sound:
        save_pictures(samples, model_dir, step)
        return
    from backend.core.engines.ml.modalities.audio.sound import save_sounds, spectrograms

    samples = samples[:SOUND_COUNT]
    save_pictures(spectrograms(samples).flip(2), model_dir, step, columns=SOUND_COLUMNS)  # low frequencies at the bottom
    folder = model_dir / PICTURE_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / f"step-{step}.wav.part"
    save_sounds(samples, partial)
    partial.replace(folder / f"step-{step}.wav")


def save_pictures(samples: torch.Tensor, model_dir: Path, step: int, columns: int = 8) -> Path | None:
    """Write ``samples`` ([N, C, H, W] or [N, C, T, H, W], pixels in [-1, 1]) as the grid of ``step``; None when they are
    not pictures."""
    if not len(samples) or not is_picture_shape(list(samples.shape[1:])):
        return None
    folder = model_dir / PICTURE_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    clips = samples.dim() == CLIP_RANK
    path = folder / f"step-{step}.{'webp' if clips else 'png'}"
    partial = path.with_suffix(".part")  # the run page may read the folder while this writes
    if clips:
        first, *others = [_grid(frame, min(CLIP_COLUMNS, len(samples))).convert("RGB") for frame in samples.unbind(2)]
        first.save(partial, format="WEBP", save_all=True, append_images=others, duration=FRAME_MS, loop=0, quality=90)
    else:
        _grid(samples, min(columns, len(samples))).save(partial, format="PNG")
    partial.replace(path)
    return path


def list_pictures(model_dir: Path) -> list[tuple[int, Path]]:
    """``(step, file)`` of the previews kept with a model, first step first."""
    folder = model_dir / PICTURE_FOLDER
    if not folder.is_dir():
        return []
    return sorted((int(m.group(1)), p) for p in folder.iterdir() if (m := _NAME.match(p.name)))


def list_sounds(model_dir: Path) -> dict[int, Path]:
    """The WAV file of each step whose preview is a sound."""
    folder = model_dir / PICTURE_FOLDER
    if not folder.is_dir():
        return {}
    return {int(m.group(1)): p for p in folder.iterdir() if (m := _SOUND_NAME.match(p.name))}
