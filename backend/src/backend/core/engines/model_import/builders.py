"""Build a library model on the meta device from its name or config: the module, example inputs and where its
weights are. Nothing here downloads weights or runs a model's own code."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from backend.core.engines.model_import.config import MODEL_IMPORT
from backend.core.engines.model_import.errors import ModelImportError, RemoteCodeError
from backend.core.engines.model_import.graph import Dims
from backend.core.engines.model_import.hub import file_url
from backend.core.engines.model_import.library import recording_constructors

IMAGE_INPUT_DIMS = 3  # (channels, height, width)


@dataclass
class BuiltModel:
    module: nn.Module
    inputs: dict[str, torch.Tensor]  # meta tensors
    dims: Dims
    model_class: str
    note: str
    weights_url: str | None  # where the pretrained weights are, if anywhere
    weights_format: str  # "safetensors" | "torch"
    name: str


def _image_inputs(name: str, channels: int, size: int) -> dict[str, torch.Tensor]:
    return {name: torch.empty(MODEL_IMPORT.trace_batch, channels, size, size, device="meta")}


def _dims(sequence: bool = False) -> Dims:
    return Dims(
        batch=MODEL_IMPORT.trace_batch,
        sequence=MODEL_IMPORT.trace_sequence if sequence else None,
        sequence_example=MODEL_IMPORT.sequence_example if sequence else None,
    )


def _short(model_id: str) -> str:
    return model_id.rsplit("/", 1)[-1][:100]


def build_torchvision(model_id: str) -> BuiltModel:
    """A torchvision classification model by name (``resnet18``), without weights."""
    models = importlib.import_module("torchvision.models")
    if model_id not in models.list_models():
        raise ModelImportError(f"torchvision has no model {model_id!r}")
    with torch.device("meta"), recording_constructors():
        module = models.get_model(model_id, weights=None).eval()
    url = None
    try:
        url = models.get_model_weights(model_id).DEFAULT.url
    except (ValueError, AttributeError, KeyError):
        url = None
    return BuiltModel(
        module=module,
        inputs=_image_inputs("x", 3, MODEL_IMPORT.image_size),
        dims=_dims(),
        model_class=type(module).__name__,
        note="built on the meta device from torchvision, no weights downloaded yet",
        weights_url=url,
        weights_format="torch",
        name=model_id,
    )


def build_timm(model_id: str) -> BuiltModel:
    """A timm model by name, without weights; its pretrained weights are on the Hub when timm names a repository."""
    timm = importlib.import_module("timm")
    if model_id not in timm.list_models(pretrained=False):
        raise ModelImportError(f"timm has no model {model_id!r}")
    with torch.device("meta"), recording_constructors():
        module = timm.create_model(model_id, pretrained=False).eval()
    cfg = getattr(module, "pretrained_cfg", {}) or {}
    channels, size = 3, MODEL_IMPORT.image_size
    if isinstance(cfg.get("input_size"), tuple | list) and len(cfg["input_size"]) == IMAGE_INPUT_DIMS:
        channels, size = int(cfg["input_size"][0]), int(cfg["input_size"][1])
    hub_id = cfg.get("hf_hub_id")
    return BuiltModel(
        module=module,
        inputs=_image_inputs("x", channels, size),
        dims=_dims(),
        model_class=type(module).__name__,
        note="built on the meta device from timm, no weights downloaded yet",
        weights_url=file_url(hub_id, "model.safetensors") if hub_id else None,
        weights_format="safetensors",
        name=model_id,
    )


def model_type_of(config: dict[str, Any]) -> str | None:
    """The ``model_type`` of a Hub config; when it is missing (older repositories, e.g. ``prajjwal1/bert-tiny``) the
    type of its first architecture's config class (ISS-0246). None when it cannot be told."""
    if config.get("model_type"):
        return str(config["model_type"])
    transformers = importlib.import_module("transformers")
    for name in config.get("architectures") or []:
        found = getattr(getattr(transformers, name, None), "config_class", None)
        found_type = getattr(found, "model_type", None)
        if found_type:
            return str(found_type)
    return None


def needs_remote_code(config: dict[str, Any]) -> bool:
    """Whether a Hub config asks for the repository's own modelling code."""
    if config.get("auto_map"):
        return True
    transformers = importlib.import_module("transformers")
    architectures = config.get("architectures") or []
    known = transformers.CONFIG_MAPPING
    return model_type_of(config) not in known or any(not hasattr(transformers, a) for a in architectures)


def build_huggingface(model_id: str, config: dict[str, Any]) -> BuiltModel:
    """A transformers model from its ``config.json`` (on the meta device). Raises RemoteCodeError when the model
    needs its repository's own code: that code is never run on this server."""
    if not config.get("auto_map") and model_type_of(config) is None:
        raise ModelImportError(
            f"{model_id}: its config.json names no model_type and no architecture this server knows, so the model "
            "type cannot be told. Ask the repository to complete config.json."
        )
    if needs_remote_code(config):
        raise RemoteCodeError(
            f"{model_id} needs its own modelling code (trust_remote_code). Running repository code is not supported "
            "here: it would need the sandboxed runner (ISS-0122)."
        )
    transformers = importlib.import_module("transformers")
    config_class = transformers.CONFIG_MAPPING[model_type_of(config)]
    settings = {k: v for k, v in config.items() if k not in ("model_type", "transformers_version")}
    cfg = config_class.from_dict(settings)
    architectures = config.get("architectures") or []
    model_class = getattr(transformers, architectures[0]) if architectures else transformers.AutoModel
    with torch.device("meta"), recording_constructors():
        module = (model_class(cfg) if architectures else model_class.from_config(cfg)).eval()
    main = getattr(module, "main_input_name", "input_ids")
    if main == "pixel_values":
        size = getattr(cfg, "image_size", MODEL_IMPORT.image_size)
        size = int(size[0] if isinstance(size, list | tuple) else size)
        inputs = _image_inputs(main, int(getattr(cfg, "num_channels", 3)), size)
        dims = _dims()
    elif main == "input_ids":
        inputs = {
            main: torch.zeros(MODEL_IMPORT.trace_batch, MODEL_IMPORT.trace_sequence, dtype=torch.long, device="meta")
        }
        if getattr(cfg, "is_encoder_decoder", False):  # the target tokens, as the encoder's source
            inputs["decoder_input_ids"] = inputs[main].clone()
        dims = _dims(sequence=True)
    else:
        raise ModelImportError(f"Models whose input is {main!r} cannot be imported yet (images and token ids can)")
    return BuiltModel(
        module=module,
        inputs=inputs,
        dims=dims,
        model_class=type(module).__name__,
        note="config read on the meta device, no weights downloaded yet",
        weights_url=file_url(model_id, "model.safetensors"),
        weights_format="safetensors",
        name=_short(model_id),
    )
