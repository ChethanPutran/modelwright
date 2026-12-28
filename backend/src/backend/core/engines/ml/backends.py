"""The backend registry: how a model is built and trained.

`hf-transformers` is the text trainer. The torch-graph backend (Model Studio) joins in step 3 of
docs/architecture/modality-generalization.md; `core.ml` cannot import it, so it will register itself from above.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from typing import Any

from backend.core.engines.ml.registry import Registry
from backend.core.platform.first_party import install_hint, provider

DEFAULT_BACKEND = "hf-transformers"


@dataclass(frozen=True)
class Backend:
    name: str
    label: str
    modalities: tuple[str, ...]
    tasks: tuple[str, ...]
    trainer: str  # "package.module:function", imported when a run starts


BACKENDS: Registry[Backend] = Registry("backend")
BACKENDS.register(
    "hf-transformers",
    Backend(
        "hf-transformers",
        "Hugging Face transformers",
        modalities=("text",),
        tasks=("language_modeling", "masked_language_modeling"),
        trainer="backend.core.engines.ml.modalities.text.trainer:train_language_model",
    ),
)


def backend_for(modality: str, task: str) -> Backend:
    for name in BACKENDS:
        b = BACKENDS.get(name)
        if modality in b.modalities and task in b.tasks:
            return b
    raise ValueError(f"No backend trains task {task!r} on {modality!r} data yet")


def load_trainer(name: str) -> Callable[..., dict[str, Any]]:
    """The training function of a backend; ValueError naming the first-party plugin that brings it when it is not here."""
    plugin = provider("training_backend", name) if name not in BACKENDS else None
    if plugin is not None:
        label = plugin.provides["training_backend"][name]
        raise ValueError(f"To train {label}, {install_hint(plugin)}")
    module, _, function = BACKENDS.get(name).trainer.partition(":")
    trainer: Callable[..., dict[str, Any]] = getattr(import_module(module), function)
    return trainer
