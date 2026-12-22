"""The backend registry: how a model is built and trained.

`hf-transformers` is the text trainer. The torch-graph backend (Model Studio) joins in step 3 of
docs/architecture/modality-generalization.md; `core.ml` cannot import it, so it will register itself from above.
"""

from __future__ import annotations

from dataclasses import dataclass

from backend.core.engines.ml.registry import Registry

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


BACKENDS.register(
    "hf-vlm",
    Backend(
        "hf-vlm",
        "Hugging Face vision-language models (LoRA)",
        modalities=("image_text", "multimodal"),
        tasks=("image_captioning",),
        trainer="backend.core.engines.ml.modalities.image_text.trainer:train_vlm",
    ),
)


def backend_for(modality: str, task: str) -> Backend:
    for name in BACKENDS:
        b = BACKENDS.get(name)
        if modality in b.modalities and task in b.tasks:
            return b
    raise ValueError(f"No backend trains task {task!r} on {modality!r} data yet")
