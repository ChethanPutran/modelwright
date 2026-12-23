"""The rows a data graph passes between steps, and how an image row becomes pixels.

A row is an id, its non-media values (``fields``) and, for image data, an ``ImageRef``: the source file plus the
operations steps asked for (resize, crop, augment, normalise). Planning a step only records operations, so a preview
and a build share the same plan and pixels are decoded once, when a sample is shown or the dataset is written.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from PIL import Image

from backend.core.engines.ml.modalities.image.transforms import augment, center_crop, seeded, square_resize

# ImageNet channel statistics, for the 'imagenet' normalisation recorded in the dataset manifest.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class StepError(ValueError):
    """A step cannot run with its settings or its input; ``node_id`` and ``field`` say where."""

    def __init__(self, message: str, node_id: str | None = None, field: str | None = None) -> None:
        super().__init__(message)
        self.node_id = node_id
        self.field = field


class RunStopped(RuntimeError):
    """The user stopped the build."""


class PreviewTimeout(RuntimeError):
    """A preview took longer than its time limit."""


@dataclass(frozen=True)
class ImageRef:
    """An image file and the operations to apply to it, in order."""

    path: str
    root: str
    ops: tuple[dict[str, Any], ...] = ()

    def with_op(self, op: dict[str, Any]) -> ImageRef:
        return replace(self, ops=(*self.ops, op))

    def normalisation(self) -> dict[str, Any] | None:
        """The last normalisation asked for (recorded, not applied to the stored 8-bit pixels)."""
        found = [op for op in self.ops if op["op"] == "normalise"]
        return found[-1] if found else None

    def online_augment(self) -> dict[str, Any] | None:
        """The last augmentation left to the loader (an Augment step 'at load time'), without its ``op`` key."""
        found = [op for op in self.ops if op["op"] == "online_augment"]
        return {k: v for k, v in found[-1].items() if k != "op"} if found else None


@dataclass(frozen=True)
class Row:
    id: str
    fields: dict[str, Any] = field(default_factory=dict)
    image: ImageRef | None = None
    variant: str | None = None  # "original" | "augmented" once an augment step saw the row
    audio: str | None = None  # a WAV file a generator wrote in the run's work folder (speech kinds)

    def with_fields(self, **values: Any) -> Row:
        return replace(self, fields={**self.fields, **values})


@dataclass
class RunContext:
    """What steps need besides their settings: the project, a dataset lookup and the pause/stop/time check."""

    project_id: str
    dataset_path: Callable[[str], Path]  # dataset id -> its path (raises StepError when unknown here)
    check_path: Callable[[str], Path]  # literal path -> resolved path, refused outside the allowed folders
    checkpoint: Callable[[], None] = lambda: None
    sample_rows: int | None = None  # None: every row (a build)
    seed: int = 0
    # Generators the graph's generator steps name, looked up before the run (steps/generator.py, D25).
    generators: dict[str, dict[str, Any]] = field(default_factory=dict)
    work_dir: Path | None = None  # where steps may write files for this run (generated images); removed after it
    # For generators that call a model: the project secrets their documents reference (read before the run; a name
    # that could not be read maps to the reason in secret_errors), where answers are cached, in-step progress
    # (node id, fraction 0-1, message) and, in tests, a fake model client.
    secrets: dict[str, str] = field(default_factory=dict)
    secret_errors: dict[str, str] = field(default_factory=dict)
    cache_dir: Path | None = None
    progress: Callable[[str, float, str], None] = lambda node_id, fraction, message: None
    llm_client: Callable[[Any], Any] | None = None
    columns_only: bool = False  # the run only finds the columns: steps that call a paid model must not


def materialise(ref: ImageRef) -> Image.Image:
    """Decode the image as RGB and apply its operations (normalisation and online augmentation are metadata for the
    loader and are skipped)."""
    with Image.open(ref.path) as src:
        img = src.convert("RGB")
    for op in ref.ops:
        kind = op["op"]
        if kind == "resize":
            img = square_resize(img, int(op["size"]))
        elif kind == "crop":
            img = center_crop(img, int(op["width"]), int(op["height"]))
        elif kind == "augment":
            img = augment(img, op)
    return img


def output_size(ref: ImageRef) -> tuple[int, int]:
    """(width, height) after the operations, reading only the file header."""
    with Image.open(ref.path) as src:
        width, height = src.size
    for op in ref.ops:
        if op["op"] == "resize":
            width = height = int(op["size"])
        elif op["op"] == "crop":
            width, height = min(int(op["width"]), width), min(int(op["height"]), height)
    return width, height


__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "ImageRef",
    "PreviewTimeout",
    "Row",
    "RunContext",
    "RunStopped",
    "StepError",
    "materialise",
    "output_size",
    "seeded",  # from ml.modalities.image.transforms, re-exported for the steps
]
