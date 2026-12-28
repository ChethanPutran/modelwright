"""Memory a step needs before it starts, estimated from its model and batch (ISS-0005).

The scheduler admits a step only when this much memory is free. Where the model size is known (a scratch language
model from its layer sizes, or a model folder on disk with ``config.json`` or weights), the estimate is

    weights and optimizer state   bytes per parameter: 16 for full training with AdamW in fp32 (weights, gradients,
                                  two moments), 4 when only LoRA adapters train or for inference, 2 for a bf16 model
    activations                   batch x tokens x (layers x hidden x 20 + vocabulary) x 4 bytes; the logits term
                                  dominates small models
    runtime                       0.7 GB for Python, PyTorch and the tokenizer

It is a rough figure, meant to stop two large steps from starting together on a small machine. It never goes below
the per-stage default, and a ``memory_gb`` resource on the step always wins.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.core.engines.ml.runtime.prompt_runtime import BASE_DIR, is_prompt_model

logger = logging.getLogger(__name__)

GB = 1024**3
RUNTIME_GB = 0.7
ACTIVATION_FACTOR = 20
DEFAULT_VOCAB = 32_000  # a scratch model's tokenizer is often trained later in the same pipeline
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".onnx")


@dataclass(frozen=True)
class Estimate:
    memory_gb: float
    basis: str  # how it was worked out, shown when a step cannot start


@dataclass(frozen=True)
class ModelShape:
    parameters: int
    layers: int
    hidden: int
    vocab: int


def lm_parameters(layers: int, hidden: int, vocab: int, positions: int = 1024) -> int:
    """GPT-style parameter count: 12·L·d² for attention and MLP, plus embeddings and norms."""
    return layers * (12 * hidden * hidden + 13 * hidden) + vocab * hidden + positions * hidden + 2 * hidden


def shape_from_config(config: dict[str, Any]) -> ModelShape | None:
    """Layers, hidden size and vocabulary from a transformers ``config.json``."""
    layers = config.get("n_layer") or config.get("num_hidden_layers")
    hidden = config.get("n_embd") or config.get("hidden_size") or config.get("d_model")
    vocab = config.get("vocab_size") or DEFAULT_VOCAB
    if not layers or not hidden:
        return None
    positions = config.get("n_positions") or config.get("max_position_embeddings") or 1024
    return ModelShape(
        lm_parameters(int(layers), int(hidden), int(vocab), int(positions)),
        int(layers),
        int(hidden),
        int(vocab),
    )


def weights_bytes(model_dir: Path) -> int:
    return sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file() and f.suffix in WEIGHT_SUFFIXES)


def _local_dir(value: Any) -> Path | None:
    if not isinstance(value, str) or not value or value.startswith("@stage:"):
        return None
    path = Path(value).expanduser()
    return path if path.is_dir() else None


def shape_of_dir(model_dir: Path) -> ModelShape | None:
    """The shape of a model folder from its ``config.json``; None without one."""
    config = model_dir / "config.json"
    if is_prompt_model(model_dir):
        config = model_dir / BASE_DIR / "config.json"
    if not config.is_file():
        return None
    try:
        return shape_from_config(json.loads(config.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        logger.debug("Unreadable model config %s", config, exc_info=True)
        return None


def activations_gb(batch: int, tokens: int, shape: ModelShape) -> float:
    """Training activations of a language model for one batch (the formula in the module docstring)."""
    return 4 * batch * tokens * (shape.layers * shape.hidden * ACTIVATION_FACTOR + shape.vocab) / GB


def _training_estimate(cfg: dict[str, Any], model_value: Any, bytes_per_param: int) -> Estimate | None:
    batch = int(cfg.get("batch_size") or 8)
    tokens = int(cfg.get("max_length") or 128)
    model_dir = _local_dir(model_value)
    shape = shape_of_dir(model_dir) if model_dir else None
    basis = f"model at {model_dir}" if shape else ""
    scratch = cfg.get("init") == "scratch" or (not model_value and cfg.get("n_layer"))
    if shape is None and scratch:
        layers, hidden = int(cfg.get("n_layer") or 2), int(cfg.get("n_embd") or 128)
        vocab = int(cfg.get("vocab_size") or DEFAULT_VOCAB)
        shape = ModelShape(lm_parameters(layers, hidden, vocab, tokens), layers, hidden, vocab)
        basis = f"scratch model, {layers} layers x {hidden} hidden"
    if shape is None:
        return None
    gb = RUNTIME_GB + bytes_per_param * shape.parameters / GB + activations_gb(batch, tokens, shape)
    return Estimate(
        round(gb, 1),
        f"{basis}, {shape.parameters / 1e6:.1f}M parameters, batch {batch} x {tokens} tokens",
    )


def _inference_estimate(model_value: Any) -> Estimate | None:
    model_dir = _local_dir(model_value)
    if model_dir is None:
        return None
    size = weights_bytes(model_dir)
    if not size:
        return None
    # Weights loaded once, a working copy during optimization, and activations for a small batch.
    gb = RUNTIME_GB + 2.5 * size / GB
    return Estimate(round(gb, 1), f"model at {model_dir}, {size / 1e6:.0f} MB of weights")


def _flat_config(node: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = dict(getattr(getattr(node, "config", None), "parameters", None) or {})
    job_config = getattr(getattr(node, "job", None), "config", None)
    if job_config is not None and hasattr(job_config, "model_dump"):
        cfg.update({k: v for k, v in job_config.model_dump().items() if v not in (None, "", [])})
    return cfg


def _job_value(node: Any, *paths: str) -> Any:
    for path in paths:
        obj: Any = getattr(node, "job", None)
        for part in path.split("."):
            obj = getattr(obj, part, None)
        if obj:
            return obj
    return None


def estimate_memory(node: Any, upstream_model: str | None = None) -> Estimate | None:
    """The estimated memory for ``node``, or None when its model is not known before it runs.

    ``upstream_model`` is the model an earlier step produced, used when the node names none itself."""
    node_type = getattr(getattr(node, "type", None), "value", getattr(node, "type", None))
    cfg = _flat_config(node)
    try:
        if node_type == "model_training":
            if cfg.get("model_type") == "graph":
                return None  # graph models are small next to the 1.5 GB default
            model = _job_value(node, "train_model_config.model_path", "train_model_config.model_name") or cfg.get(
                "model_name"
            )
            return _training_estimate(cfg, model, 16)
        if node_type == "model_finetuning":
            model = (
                _job_value(node, "base_model_config.model_path", "base_model_config.model_name")
                or cfg.get("model_path")
                or upstream_model
            )
            lora = str(cfg.get("strategy_type") or "lora").lower() != "full"
            return _training_estimate(cfg, model, 4 if lora else 16)
        if node_type in ("model_evaluation", "optimization", "batch_inference"):
            model = (
                _job_value(node, "config.model_path", "config.input_model_path") or cfg.get("model_path") or upstream_model
            )
            return _inference_estimate(model)
    except (TypeError, ValueError, OSError):
        logger.debug("Could not estimate memory for %s", getattr(node, "id", node), exc_info=True)
    return None
