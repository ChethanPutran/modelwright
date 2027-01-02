"""Load a Hugging Face language model as it was saved: full, int8, half precision, or with a learned prompt (D31 §4).

The one loader of the format: the model server, evaluation and batch inference call it. Standalone like
``graph_runtime``: a model image carries this file, so it imports nothing from ``backend``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForMaskedLM

logger = logging.getLogger(__name__)


def _linear_for_conv1d(model: torch.nn.Module) -> None:
    """Give the model the layers its int8 weights were saved from: GPT-2's Conv1D was quantized as a Linear."""
    from transformers.pytorch_utils import Conv1D

    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, Conv1D):
                setattr(module, name, torch.nn.Linear(child.weight.shape[0], child.weight.shape[1]))


def load_language_model(model_dir: str | Path, info: Mapping[str, Any]) -> Any:
    """The model in ``model_dir``; ``info`` is its ``optimization.json`` (empty when it was not optimized)."""
    folder = Path(model_dir)
    if (folder / "prompt.json").is_file():  # a learned prompt or prefix in front of an unchanged model
        try:
            from prompt_runtime import load_prompt_model
        except ImportError:
            from backend.core.engines.ml.runtime.prompt_runtime import load_prompt_model
        return load_prompt_model(folder)
    if info.get("format") == "torch_module":
        # Older optimized models were whole pickled modules (ISS-0003, ISS-0739). Only files this platform wrote get
        # here; optimizing the model again gives the safe format.
        logger.warning("Loading a pickled model from %s; re-run optimization to replace it", folder)
        return torch.load(folder / info["file"], weights_only=False, map_location="cpu")
    config: Any = AutoConfig.from_pretrained(folder)
    masked = any(a.endswith("ForMaskedLM") for a in (config.architectures or []))
    kind: Any = AutoModelForMaskedLM if masked else AutoModelForCausalLM
    if info.get("format") != "quantized_state_dict":
        model = kind.from_pretrained(folder)
        # CPU kernels for fp16/bf16 are slow or missing
        return model.float() if info.get("format") == "half_precision" else model
    # Rebuild the architecture, quantize the same layers, then load the int8 state dict without unpickling code.
    model = kind.from_config(config)
    if info.get("conv1d_as_linear"):
        _linear_for_conv1d(model)
    quantize: Any = torch.ao.quantization.quantize_dynamic  # untyped in torch
    model = quantize(model, set(info.get("layers") or []), dtype=torch.qint8)
    model.load_state_dict(torch.load(folder / info["file"], weights_only=True, map_location="cpu"))
    return model
