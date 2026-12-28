"""Per-modality adapters and the modality registry.

A modality is what the data is (text, image, ...). Text lives in `text/`; tabular and image have their readers in
`tabular/` and `image/` (Model Studio graphs train on them). Image, time series, audio and video have featurizers (the featurize
stage) that turn raw data into an image folder or a table for those readers. Modalities that are planned but not built
are listed with `available=False` so the catalog can show them as "coming soon"; they have no code.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.core.engines.ml.registry import Registry, UnknownEntryError
from backend.core.platform.first_party import install_hint, provider

DEFAULT_MODALITY = "text"


@dataclass(frozen=True)
class Modality:
    """What the neutral drivers (optimization, batch inference) need from a data type.

    Each hook takes a model path or a loaded model, so the drivers never import a modality's tokenizer or readers.
    """

    name: str
    label: str
    available: bool = True
    # False while the data can be featurized but no training backend reads it yet: the training stage lists it as
    # "coming soon" (the image-text modality until D24 phase 3).
    trainable: bool = True
    # model_path -> (model, processor, info); info is the optimization.json of an optimized model, or {}.
    load_model: Callable[[str], tuple[Any, Any, dict[str, Any]]] | None = None
    # (model, processor) -> milliseconds for one forward pass on a representative input.
    probe_latency_ms: Callable[[Any, Any], float] | None = None
    # Fix up a model before dynamic int8 quantization (e.g. GPT-2's Conv1D -> Linear).
    prepare_for_quantization: Callable[[Any], None] = field(default=lambda model: None)
    # (model_path, dataset_path, max_batches) -> {"metrics": {...}}; the metric that compares before and after.
    evaluate: Callable[..., dict[str, Any]] | None = None
    comparison_metric: str | None = None
    # Supervised data readers: does this modality own the path, and (path, target, task, graph input shape) ->
    # (inputs, targets, DataSpec). See modalities/data.py.
    accepts: Callable[[Path], bool] | None = None
    load_dataset: Callable[..., Any] | None = None
    # Raw data -> what a trainer reads (the featurize stage): (dataset_path, output_dir, config: FeaturizeConfig,
    # report) -> {"output_path", "stats", "summary"}. Each featurizer reads its own fields of the config.
    featurize: Callable[..., dict[str, Any]] | None = None
    # A folder that is no table or manifest -> records with the target field, or None when it is not this modality's:
    # (folder, target field). See modalities/data.py, labelled_records.
    read_records: Callable[[Path, str], list[dict[str, Any]] | None] | None = None

    def require(self, hook: str) -> Any:
        fn = getattr(self, hook)
        if not self.available or fn is None:
            raise ValueError(f"The {self.label.lower()} modality does not support {hook.replace('_', ' ')} yet")
        return fn


MODALITIES: Registry[Modality] = Registry("modality")
MODALITIES.register("text", "backend.core.engines.ml.modalities.text.modality:TEXT")
MODALITIES.register("tabular", "backend.core.engines.ml.modalities.tabular.modality:TABULAR")
MODALITIES.register("image", "backend.core.engines.ml.modalities.image.modality:IMAGE")
MODALITIES.register("timeseries", "backend.core.engines.ml.modalities.timeseries.modality:TIMESERIES")
MODALITIES.register("image_text", "backend.core.engines.ml.modalities.image_text.modality:IMAGE_TEXT")
MODALITIES.register("multimodal", "backend.core.engines.ml.modalities.multimodal.modality:MULTIMODAL")
MODALITIES.register("video_text", "backend.core.engines.ml.modalities.video_text.modality:VIDEO_TEXT")
MODALITIES.register("audio_text", "backend.core.engines.ml.modalities.audio_text.modality:AUDIO_TEXT")
MODALITIES.register("image_annotation", "backend.core.engines.ml.modalities.image_annotation.modality:IMAGE_ANNOTATION")
MODALITIES.register("audio", "backend.core.engines.ml.modalities.audio.modality:AUDIO")
MODALITIES.register("video", "backend.core.engines.ml.modalities.video.modality:VIDEO")
MODALITIES.register("point_cloud", "backend.core.engines.ml.modalities.point_cloud.modality:POINT_CLOUD")


def get_modality(name: str | None = None) -> Modality:
    name = (name or DEFAULT_MODALITY).lower()
    plugin = provider("modality", name) if name not in MODALITIES else None
    if plugin is not None:
        raise ValueError(f"To use {plugin.provides['modality'][name].lower()} data, {install_hint(plugin)}")
    return MODALITIES.get(name)


__all__ = ["DEFAULT_MODALITY", "MODALITIES", "Modality", "UnknownEntryError", "get_modality"]
