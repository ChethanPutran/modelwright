"""Facts about a stored model folder, read from the files the platform wrote (no model is loaded).

Graph models (Model Studio) carry ``spec.json`` (input kind, task, classes, image size), ``metrics.json`` from
training (seed, device, dataset) and ``weights.safetensors``; language models carry ``config.json`` and
``model.safetensors``; an optimized model of either kind adds ``optimization.json``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.runtime.manifest import describe
from backend.core.engines.ml.runtime.prompt_runtime import BASE_DIR
from backend.core.platform.storage.sizes import folder_size

logger = logging.getLogger(__name__)

# Short names of optimization formats (optimization.json "format"), for tags and labels.
OPTIMIZATION_LABELS = {"quantized_state_dict": "int8", "pruned": "pruned", "half_precision": "bf16", "onnx": "onnx"}
LM_WEIGHTS = "model.safetensors"
DEPLOYMENT_STEP = "model_deployment"  # the pipeline step type that deploys a model


def _json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _safetensors_parameters(path: Path) -> int | None:
    """Parameter count from a safetensors header (tensor shapes), without reading the weights."""
    if not path.is_file():
        return None
    try:
        from safetensors import safe_open

        total = 0
        with safe_open(str(path), framework="numpy") as weights:
            names = weights.keys()
            for name in names:
                count = 1
                for dim in weights.get_slice(name).get_shape():
                    count *= int(dim)
                total += count
        return total
    except (OSError, ValueError, RuntimeError) as exc:
        logger.warning("Could not read the parameter count of %s: %s", path, exc)
        return None


def optimization_label(model_path: str) -> str | None:
    info = _json(Path(model_path) / graph_runtime.OPTIMIZATION_FILE)
    return OPTIMIZATION_LABELS.get(str(info.get("format") or "")) if info else None


def describe_model(model_path: str) -> dict[str, Any]:
    """What the registry, deployments and export screens show about a model folder.

    Keys: ``exists``, ``kind`` (graph | language_model | vlm), ``input_kind`` (image_folder | tabular | text | image_text), ``task``,
    ``classes``, ``parameters``, ``input_spec``, ``size_bytes``, ``optimization``, ``architecture``, ``seed``, ``data_seed``,
    ``device``, ``torch_version``, ``dataset_path``, ``dataset_rows``, ``validation_split``, ``graph_name``.
    Unknown values are None.
    """
    path = Path(model_path)
    facts: dict[str, Any] = {
        "exists": path.exists(),
        "kind": None,
        "input_kind": None,
        "task": None,
        "classes": None,
        "parameters": None,
        "input_spec": None,
        "size_bytes": folder_size(path),
        "optimization": None,
        "architecture": None,
        "seed": None,
        "data_seed": None,
        "device": None,
        "torch_version": None,
        "dataset_path": None,
        "dataset_rows": None,
        "validation_split": None,
        "graph_name": None,
    }
    if not path.is_dir():
        return facts
    info = _json(path / graph_runtime.OPTIMIZATION_FILE)
    facts["optimization"] = OPTIMIZATION_LABELS.get(str(info.get("format") or "")) if info else None
    facts["torch_version"] = info.get("torch_version")
    manifest = describe(path)
    if manifest.is_graph:
        spec = _json(path / graph_runtime.SPEC_FILE)
        trained = graph_runtime.training_metrics(path)
        size = list(spec.get("image_size") or [])
        features = list(spec.get("features") or [])
        facts.update(
            {
                "kind": "graph",
                "input_kind": spec.get("kind"),
                "task": spec.get("task"),
                "classes": list(spec.get("classes") or []) or None,
                "parameters": ((trained.get("parameters") or {}).get("total"))
                or _safetensors_parameters(path / graph_runtime.WEIGHTS_FILE),
                "input_spec": (
                    f"image float32 [B, {', '.join(str(d) for d in size)}]"
                    if spec.get("kind") == "image_folder" and size
                    else f"table float32 [B, {len(features)}]"
                    if features
                    else None
                ),
                "architecture": _json(path / "graph.json").get("name"),
                "graph_name": _json(path / "graph.json").get("name"),
                "seed": trained.get("seed"),
                "data_seed": trained.get("data_seed", trained.get("seed")),
                "device": trained.get("device"),
                "dataset_path": trained.get("dataset_path"),
                "dataset_rows": trained.get("dataset_rows"),
                "validation_split": trained.get("validation_split"),
            }
        )
        return facts
    weights = path / BASE_DIR if manifest.soft_prompt else path  # a learned prompt keeps its model in base/
    config = _json(weights / "config.json")
    if config and manifest.kind == "vision_language":
        architectures = config.get("architectures") or []
        facts.update(
            {
                "kind": "vlm",
                "input_kind": "image_text",
                "task": "image_captioning",
                "parameters": _safetensors_parameters(path / LM_WEIGHTS),
                "input_spec": "image (base64 PNG or JPEG) and an optional prompt",
                "architecture": architectures[0] if architectures else config.get("model_type"),
            }
        )
        return facts
    if config:
        architectures = config.get("architectures") or []
        facts.update(
            {
                "kind": "language_model",
                "input_kind": "text",
                "task": "language_model",
                "parameters": _safetensors_parameters(weights / LM_WEIGHTS),
                "input_spec": "token ids int64 [B, T]",
                "architecture": architectures[0] if architectures else config.get("model_type"),
            }
        )
    return facts


def model_uri_of(step: dict[str, Any]) -> str:
    """The model a deployment (or batch, evaluation) step used: its setting, or the input wired from upstream."""
    settings = step.get("settings") or {}
    resolved = step.get("resolved_inputs") or {}
    return str(settings.get("model_path") or resolved.get("config.model_path") or "")
