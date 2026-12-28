"""Formula estimate of a training recipe (d21 "TrainingRecipe" estimate panel): parameters, peak memory and its
breakdown, steps, the learning-rate curve, and which machines it fits on.

Nothing is run: there is no dry-run batch yet, so time, throughput and cost are null and ``basis`` is ``formula``.

- **Parameters:** a Model Studio graph is counted by the graph validator; a language model from its ``config.json``
  (a local folder, or the Hugging Face cache without a download) or, for a scratch model, from its layer sizes and its
  tokenizer's vocabulary. Otherwise unknown (null), and so is the memory.
- **Memory (GB):** weights 4 bytes per parameter (fp32; mixed precision keeps fp32 master weights); optimizer state
  8 (AdamW), 4 (SGD with momentum, Muon) or about 0 (Adafactor's factored moments); workspace = gradients (4 bytes per
  parameter) + 0.7 GB runtime; activations from the graph validator's shapes (forward, doubled for backward) or the
  language-model formula of ``resource_estimate`` (halved with mixed precision).
- **Steps:** a graph's dataset is counted (rows or images) and split like the graph trainer does. A language model's
  steps depend on tokenizing the text, so they are null.
- **Fits:** a machine fits when the peak is under its largest GPU's memory (its RAM without a GPU); otherwise the
  largest halved batch that fits is suggested (recipes have no gradient accumulation setting, so the effective batch
  drops and the suggestion says so).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.core.pipeline.engine.resource_estimate import (
    GB,
    RUNTIME_GB,
    ModelShape,
    activations_gb,
    lm_parameters,
    shape_from_config,
    shape_of_dir,
)

logger = logging.getLogger(__name__)

WEIGHT_BYTES = 4
GRADIENT_BYTES = 4
OPTIMIZER_BYTES = {"adamw": 8, "sgd": 4, "muon": 4, "adafactor": 0}
MIXED_PRECISION_ACTIVATIONS = 0.5
BACKWARD_FACTOR = 2  # the validator's activations are the forward pass; backward keeps about as much again
LR_POINTS = 41
TABULAR_SUFFIXES = (".csv", ".jsonl")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}
GRAPH = "graph"


@dataclass(frozen=True)
class ModelSize:
    """What the estimate knows of the model: its parameters and either LM shape or per-sample activations."""

    parameters: int
    lm_shape: ModelShape | None = None
    activation_bytes_per_sample: float | None = None


def graph_size(validator_report: dict[str, Any]) -> ModelSize | None:
    """A graph's size from the validator report (``summary.parameters``, ``activation_bytes`` at ``batch_example``)."""
    summary = validator_report.get("summary") or {}
    params = summary.get("parameters")
    if not isinstance(params, int):
        return None
    act, batch = summary.get("activation_bytes"), summary.get("batch_example")
    per_sample = act / batch if isinstance(act, (int, float)) and isinstance(batch, int) and batch > 0 else None
    return ModelSize(params, activation_bytes_per_sample=per_sample)


def _vocab_size(tokenizer_dir: str) -> int | None:
    path = Path(tokenizer_dir) / "tokenizer.json"
    try:
        vocab = json.loads(path.read_text(encoding="utf-8")).get("model", {}).get("vocab")
    except (OSError, ValueError):
        return None
    return len(vocab) if isinstance(vocab, (dict, list)) else None


def _cached_config(model_name: str) -> dict[str, Any] | None:
    """A Hub model's config from the local Hugging Face cache (never downloads)."""
    try:
        from transformers import AutoConfig

        loaded: dict[str, Any] = AutoConfig.from_pretrained(model_name, local_files_only=True).to_dict()
    except (OSError, ValueError):
        return None
    return loaded


def lm_size(settings: dict[str, Any], model_name: str | None) -> ModelSize | None:
    """A language model's size: a local or cached pretrained model, or a scratch model with a known vocabulary."""
    shape: ModelShape | None = None
    if settings.get("init") != "scratch" and model_name:
        local = Path(model_name).expanduser()
        if local.is_dir():
            shape = shape_of_dir(local)
        else:
            config = _cached_config(model_name)
            shape = shape_from_config(config) if config else None
    if shape is None and settings.get("init") in ("scratch", "auto"):
        vocab = _vocab_size(str(settings.get("tokenizer_path") or model_name or ""))
        if vocab:
            layers, hidden = int(settings["n_layer"]), int(settings["n_embd"])
            shape = ModelShape(lm_parameters(layers, hidden, vocab, int(settings["max_length"])), layers, hidden, vocab)
    return ModelSize(shape.parameters, lm_shape=shape) if shape else None


def dataset_samples(path: str | None) -> int | None:
    """Rows of a CSV/JSONL table, rows of a Parquet file, or images in an image folder; None when unknown."""
    if not path:
        return None
    root = Path(path)
    try:
        if root.is_dir():
            return sum(1 for f in root.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES)
        if root.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            return int(pq.ParquetFile(root).metadata.num_rows)
        if root.suffix.lower() in TABULAR_SUFFIXES:
            with root.open("rb") as handle:
                lines = sum(1 for line in handle if line.strip())
            return lines - 1 if root.suffix.lower() == ".csv" else lines
    except OSError:
        logger.debug("Could not count samples in %s", root, exc_info=True)
    return None


def graph_total_steps(settings: dict[str, Any], samples: int | None) -> int | None:
    """Optimisation steps of the graph trainer: batches per epoch x epochs, capped by ``max_steps``."""
    if not samples:
        return None
    split = float(settings["validation_split"])
    n_val = max(1, int(samples * split)) if split > 0 else 0
    per_epoch = max(1, math.ceil((samples - n_val) / int(settings["batch_size"])))
    total = per_epoch * int(settings["num_epochs"])
    cap = int(settings["max_steps"])
    return min(total, cap) if cap else total


def lr_at(step: int, total: int, settings: dict[str, Any], warmup: int) -> float:
    """The learning rate at ``step`` of ``total`` under the recipe's schedule (after ``warmup`` linear steps)."""
    peak = float(settings["learning_rate"])
    if warmup and step < warmup:
        return peak * step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    scheduler = settings["scheduler"]
    if scheduler == "cosine":
        return peak * 0.5 * (1 + math.cos(math.pi * progress))
    if scheduler == "linear":
        return peak * max(0.0, 1 - progress)
    return peak


def lr_schedule(settings: dict[str, Any], total: int | None, is_graph: bool) -> list[list[float]]:
    """[[step, learning rate], ...] at most ``LR_POINTS`` points; empty without a step count."""
    if not total:
        return []
    warmup = 0 if is_graph else int(total * float(settings["warmup_ratio"]))  # the graph trainer has no warmup
    points = min(LR_POINTS, total + 1)
    steps = sorted({round(i * total / (points - 1)) for i in range(points)})
    return [[s, float(f"{lr_at(s, total, settings, warmup):.3g}")] for s in steps]


def memory_breakdown(settings: dict[str, Any], size: ModelSize, batch: int) -> dict[str, float] | None:
    """Weights, optimizer, activations and workspace in GB for one device batch; None without activations."""
    if size.lm_shape is not None:
        activations = activations_gb(batch, int(settings["max_length"]), size.lm_shape)
        if settings.get("mixed_precision", "no") != "no":
            activations *= MIXED_PRECISION_ACTIVATIONS
    elif size.activation_bytes_per_sample is not None:
        activations = BACKWARD_FACTOR * size.activation_bytes_per_sample * batch / GB
    else:
        return None
    p = size.parameters
    return {
        "weights": round(WEIGHT_BYTES * p / GB, 3),
        "optimizer": round(OPTIMIZER_BYTES.get(str(settings["optimizer"]), 8) * p / GB, 3),
        "activations": round(activations, 3),
        "workspace": round(GRADIENT_BYTES * p / GB + RUNTIME_GB, 3),
    }


def _device_memory(machine: dict[str, Any]) -> tuple[float | None, str]:
    hardware = machine.get("hardware") or {}
    gpus = [g for g in hardware.get("gpus") or [] if isinstance(g.get("memory_gb"), (int, float))]
    if gpus:
        best = max(gpus, key=lambda g: g["memory_gb"])
        return float(best["memory_gb"]), f"{best.get('name') or 'GPU'} {best['memory_gb']:g} GB"
    memory = hardware.get("memory_gb")
    return (float(memory) if isinstance(memory, (int, float)) else None), "CPU only"


def _fitting_batch(settings: dict[str, Any], size: ModelSize, limit: float) -> int | None:
    batch = int(settings["batch_size"]) // 2
    while batch >= 1:
        parts = memory_breakdown(settings, size, batch)
        if parts is not None and sum(parts.values()) <= limit:
            return batch
        batch //= 2
    return None


def fits(
    settings: dict[str, Any], size: ModelSize | None, peak: float | None, machines: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """One verdict per known machine; empty when the peak is unknown."""
    if size is None or peak is None:
        return []
    out = []
    for machine in machines:
        limit, device = _device_memory(machine)
        verdict, note = "does_not_fit", None
        if limit is None:
            continue
        if peak <= limit:
            verdict = "fits"
        elif (batch := _fitting_batch(settings, size, limit)) is not None:
            verdict, note = "fits_with_changes", f"batch {batch}"
        else:
            note = f"needs {peak:.1f} GB of {limit:g} GB"
        out.append(
            {
                "compute_target_id": str(machine.get("id")),
                "label": f"{machine.get('name') or machine.get('id')} · {device}",
                "verdict": verdict,
                "estimated_minutes": None,
                "note": note,
            }
        )
    return out


def suggestions(settings: dict[str, Any], fit_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A smaller batch when the first machine needs it. Recipes have no gradient accumulation setting (the training
    stage does not expose it), so the suggestion says the effective batch drops rather than patching one in."""
    if not fit_list or fit_list[0]["verdict"] != "fits_with_changes":
        return []
    batch = int(settings["batch_size"])
    smaller = int(str(fit_list[0]["note"]).split()[-1])
    return [
        {
            "text": f"Batch {smaller} fits on {fit_list[0]['label']}; the effective batch drops from {batch} to "
            f"{smaller}, so a lower learning rate may be needed.",
            "settings_patch": {"batch_size": smaller},
        }
    ]


def step_cap_suggestion(settings: dict[str, Any], samples: int | None) -> list[dict[str, Any]]:
    """Tell when ``max_steps`` (200 by default) ends a graph run before its ``num_epochs`` (ISS-0258)."""
    cap = int(settings.get("max_steps") or 0)
    if not cap or not samples:
        return []
    split = float(settings["validation_split"])
    n_val = max(1, int(samples * split)) if split > 0 else 0
    per_epoch = max(1, math.ceil((samples - n_val) / int(settings["batch_size"])))
    epochs = int(settings["num_epochs"])
    if per_epoch * epochs <= cap:
        return []
    return [
        {
            "text": f"Max steps {cap} ends training after {cap // per_epoch} of {epochs} epochs ({per_epoch} steps "
            "each); set it to 0 to let the epochs decide.",
            "settings_patch": {"max_steps": 0},
        }
    ]


def estimate(
    settings: dict[str, Any], size: ModelSize | None, samples: int | None, machines: list[dict[str, Any]]
) -> dict[str, Any]:
    """The ``RecipeEstimate`` contract from complete training settings (catalog defaults filled in)."""
    is_graph = settings.get("model_type") == GRAPH
    batch = int(settings["batch_size"])
    parts = memory_breakdown(settings, size, batch) if size else None
    peak = round(sum(parts.values()), 2) if parts else None
    total = graph_total_steps(settings, samples) if is_graph else None
    fit_list = fits(settings, size, peak, machines)
    limit, device = _device_memory(machines[0]) if machines else (None, "unknown device")
    on_gpu = device != "CPU only"
    return {
        "basis": "formula",
        "device_label": f"{machines[0].get('name')} · {device}" if machines else device,
        "memory_label": "VRAM" if on_gpu and machines else "RAM",
        "peak_memory_gb": peak,
        "device_memory_gb": limit,
        "memory_breakdown_gb": parts,
        "effective_batch": batch * int(settings["gradient_accumulation_steps"]),
        "total_steps": total,
        "minutes_per_run": None,
        "throughput": None,
        "cost": None,
        "parameters": {"total": size.parameters, "trainable": size.parameters} if size else None,
        "lr_schedule": lr_schedule(settings, total, is_graph),
        "fits": fit_list,
        "suggestions": [*suggestions(settings, fit_list), *(step_cap_suggestion(settings, samples) if is_graph else [])],
    }
