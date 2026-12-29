"""Tensor inspector (d21 TensorInspector): run one batch of a dataset through a graph and record tensor statistics.

The module is the platform-generated code of the graph (core components only, as the dry-run and trainer build it;
custom components cannot be in a graph yet, ISS-0123). A forward hook on each node's module records the statistics of
its output and of its parameters. Our own attention modules (``component_packs_transformer``) are asked to keep their
attention weights. ``nn.MultiheadAttention`` inside a library node is called with ``need_weights=True`` (per head)
through a pre-hook, and torch's fused inference path is avoided by running with gradients enabled (nothing is
backpropagated). Nodes lowered inline (additions, reshapes) have no module and are not recorded.

Data: one batch of a dataset's table (numeric feature columns, standardised; the last column, the target, is dropped)
or image folder (``root/<class>/<image>``, or ``root/<split>/<class>/<image>`` with ``split``), sampled with ``seed``.
With ``checkpoint`` (a trained graph model folder) its weights and its standardisation are used.

Plain module: no FastAPI or pipeline-engine imports.
"""

from __future__ import annotations

import json
import logging
import math
import random
import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.engines.ml.modalities.image.data import IMAGE_SUFFIXES
from backend.core.engines.ml.modalities.image.data import image_files as _image_files
from backend.core.engines.ml.modalities.tabular.data import TABULAR_SUFFIXES
from backend.core.engines.ml.modalities.tabular.data import read_table as _read_table
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.model_studio.diff import node_label
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.store import ModelGraphStore
from backend.core.engines.model_studio.trainer import build_module
from backend.core.engines.model_studio.validator import GRAPH_IN, analyze

logger = logging.getLogger(__name__)

HISTOGRAM_BINS = 28
ATTENTION_FILE = "attention_{node}.npy"
MAX_ATTENTION_ELEMENTS = 20_000_000  # weights kept per attention node ([B, heads, L, S])
DISPLAY_GRID = 12  # the attention map is pooled to at most this many cells per side
IMAGE_RANK = 4
TABLE_RANK = 2


class InspectionError(ValueError):
    """The graph or the data cannot be inspected; the message says what to change."""


def tensor_stats(tensor: Any) -> dict[str, Any]:
    """Shape, dtype, range, moments, non-finite counts and a histogram of the finite values."""
    import torch

    data = tensor.detach()
    values = data.float().flatten().cpu()
    finite = values[torch.isfinite(values)]
    stats: dict[str, Any] = {
        "shape": list(data.shape),
        "dtype": str(data.dtype).replace("torch.", ""),
        "device": str(data.device),
        "nan_count": int(torch.isnan(values).sum()),
        "inf_count": int(torch.isinf(values).sum()),
    }
    if finite.numel() == 0:
        return {**stats, "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0, "histogram": {"bin_edges": [], "counts": []}}
    low, high = float(finite.min()), float(finite.max())
    if high == low:
        edges = [low - 0.5, low + 0.5]
        counts = [int(finite.numel())]
    else:
        counts = torch.histc(finite, bins=HISTOGRAM_BINS, min=low, max=high).long().tolist()
        step = (high - low) / HISTOGRAM_BINS
        edges = [low + i * step for i in range(HISTOGRAM_BINS + 1)]
    return {
        **stats,
        "min": low,
        "max": high,
        "mean": float(finite.mean()),
        "std": float(finite.std()) if finite.numel() > 1 else 0.0,
        "histogram": {"bin_edges": edges, "counts": counts},
    }


def _sample(count: int, size: int, seed: int) -> list[int]:
    order = list(range(count))
    random.Random(seed).shuffle(order)
    return sorted(order[:size])


def read_batch(
    path: Path, split: str | None, in_shape: list[int | None], batch_size: int, seed: int, spec: dict[str, Any]
) -> np.ndarray:
    """One batch shaped for the graph input ``in_shape`` (``[B, F]`` for tables, ``[B, C, H, W]`` for images)."""
    if path.is_dir():
        root = path / split if split else path
        if split and not root.is_dir():
            raise InspectionError(f"The dataset has no '{split}' folder")
        if len(in_shape) != IMAGE_RANK or any(d is None for d in in_shape[1:]):
            raise InspectionError(f"An image folder needs a graph input of [B, C, H, W]; it is {in_shape}")
        files = [f for f, _ in _image_files(root)]
        if not files:
            raise InspectionError(f"No images ({', '.join(sorted(IMAGE_SUFFIXES))}) under {root.name}/<class>/")
        from PIL import Image

        size = [int(d) for d in in_shape[1:] if d is not None]
        batch = []
        for index in _sample(len(files), batch_size, seed):
            with Image.open(files[index]) as img:
                batch.append(graph_runtime.image_array(img, size))
        if spec.get("kind") != "image_folder":
            return np.stack(batch)
        return graph_runtime.normalise_images(np.stack(batch), spec.get("mean"), spec.get("std"))
    if split:
        raise InspectionError("A table has no splits; leave split empty")
    if path.suffix.lower() not in TABULAR_SUFFIXES or not path.exists():
        raise InspectionError(f"Dataset not supported: {path.name} (CSV, Parquet, JSONL or an image folder)")
    frame = _read_table(path)
    features = frame.drop(columns=spec.get("targets") or [spec.get("target") or frame.columns[-1]])
    x = features.select_dtypes("number").to_numpy(dtype=np.float32)
    if x.shape[1] != features.shape[1]:
        raise InspectionError("Feature columns must be numeric; encode or drop the others")
    if len(in_shape) != TABLE_RANK or in_shape[1] != x.shape[1]:
        raise InspectionError(f"The table has {x.shape[1]} feature columns; the graph input is {in_shape}")
    mean = np.asarray(spec["mean"], np.float32) if spec.get("mean") else x.mean(axis=0)
    std = np.asarray(spec["std"], np.float32) if spec.get("std") else x.std(axis=0)
    std = np.where(std == 0, 1.0, std).astype(np.float32)
    rows = x[_sample(len(x), batch_size, seed)]
    return np.asarray((rows - mean) / std, dtype=np.float32)


def run_inspection(
    package: ModelPackage,
    dataset_path: Path,
    split: str | None,
    batch_size: int,
    seed: int,
    output_dir: Path,
    checkpoint: Path | None = None,
) -> dict[str, Any]:
    """``{nodes, edges, duration_ms}``; attention weights are written to ``output_dir``."""
    import torch

    started = time.perf_counter()
    analysis = analyze(package)
    if analysis.errors or analysis.definition is None:
        raise InspectionError(f"The graph has {len(analysis.errors)} error(s); fix them before running a batch")
    if len(analysis.definition.inputs) != 1:
        raise InspectionError("The inspector feeds one input; this graph has several")
    port = analysis.definition.inputs[0].name
    in_shape = [analysis.env.concrete(d) for d in analysis.types[(GRAPH_IN, port)].shape]
    spec: dict[str, Any] = {}
    if checkpoint is not None:
        if not graph_runtime.is_graph_model(checkpoint):
            raise InspectionError(f"{checkpoint.name} is not a trained Model Studio graph model")
        spec = graph_runtime.read_json(checkpoint / graph_runtime.SPEC_FILE)
    x = read_batch(dataset_path, split, in_shape, batch_size, seed, spec)

    torch.manual_seed(seed)
    module, _ = build_module(analysis)
    model = module.build_model().eval()
    if checkpoint is not None:
        from safetensors.torch import load_file

        try:
            model.load_state_dict(load_file(str(checkpoint / graph_runtime.WEIGHTS_FILE)))
        except RuntimeError as exc:
            raise InspectionError(f"The checkpoint's weights do not fit this graph revision: {exc}") from exc

    nodes: dict[str, dict[str, Any]] = {}
    attention: dict[str, Any] = {}
    shapes: dict[str, list[int]] = {}
    input_key = port if port not in {n.id for n in analysis.definition.nodes} else f"{GRAPH_IN}:{port}"
    by_id = {n.id: n for n in analysis.definition.nodes}
    hooks = []
    for name, child in model.named_children():
        node = by_id.get(name)
        if node is None:
            continue
        heads = None
        for inner_name, inner in child.named_modules():
            if hasattr(inner, "keep_weights"):
                heads, inner.keep_weights = inner.num_heads, True
                hooks.append(inner.register_forward_hook(_store_weights(attention, name, inner_name)))
            elif isinstance(inner, torch.nn.MultiheadAttention):
                heads = inner.num_heads
                hooks.append(inner.register_forward_pre_hook(_keep_weights, with_kwargs=True))
                hooks.append(inner.register_forward_hook(_store_weights(attention, name, inner_name)))

        def record(_module: Any, _args: Any, output: Any, key: str = name) -> None:
            tensor = output[0] if isinstance(output, tuple) else output
            if isinstance(tensor, torch.Tensor):
                nodes[key]["output"] = tensor_stats(tensor)
                shapes[key] = list(tensor.shape)

        hooks.append(child.register_forward_hook(record))
        component = analysis.components.get(name)
        nodes[name] = {
            "label": node_label(node),
            "detail": component.label if component is not None else node.op,
            "category": "module",
            "position": None,
            "params": {p: tensor_stats(t) for p, t in child.named_parameters()},
            "has_attention": heads is not None,
            "heads": heads,
        }
    tensor = torch.from_numpy(x)
    try:
        with torch.enable_grad():  # keeps TransformerEncoderLayer off its fused path, so attention is visible
            model(tensor)
    except (RuntimeError, ValueError, TypeError, IndexError) as exc:
        raise InspectionError(f"The batch failed in the forward pass: {type(exc).__name__}: {exc}") from exc
    finally:
        for handle in hooks:
            handle.remove()
    nodes = {k: v for k, v in nodes.items() if "output" in v}  # modules the forward pass did not reach
    for key, weights in attention.items():
        if key in nodes and weights.numel() <= MAX_ATTENTION_ELEMENTS:
            np.save(output_dir / ATTENTION_FILE.format(node=key), weights.numpy())
        elif key in nodes:
            nodes[key]["has_attention"] = False
    input_stats = tensor_stats(tensor)
    shapes[input_key] = input_stats["shape"]
    nodes = {
        input_key: {
            "label": port,
            "detail": f"{input_stats['dtype']} {input_stats['shape']}",
            "category": "input",
            "position": None,
            "output": input_stats,
            "params": {},
            "has_attention": False,
            "heads": None,
        },
        **nodes,
    }
    edges = [
        {"src": src, "dst": dst, "shape": shapes[src]}
        for dst in nodes
        for src in _recorded_sources(analysis, dst, nodes, input_key)
    ]
    return {"nodes": nodes, "edges": edges, "duration_ms": round((time.perf_counter() - started) * 1000)}


def _recorded_sources(analysis: Any, node: str, recorded: dict[str, Any], input_key: str) -> list[str]:
    """The recorded nodes feeding ``node``, looking through inline nodes (no module, so no statistics)."""
    found: list[str] = []
    stack = [ep.node for ep in analysis.inputs_of.get(node, {}).values()]
    seen: set[str] = set()
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        key = input_key if current == GRAPH_IN else current
        if key in recorded:
            found.append(key)
        else:
            stack.extend(ep.node for ep in analysis.inputs_of.get(current, {}).values())
    return sorted(set(found))


def _keep_weights(_module: Any, args: Any, kwargs: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    return args, {**kwargs, "need_weights": True, "average_attn_weights": False}


def _store_weights(attention: dict[str, Any], node: str, inner: str) -> Any:
    def hook(module: Any, _args: Any, output: Any) -> None:
        weights = output[1] if isinstance(output, tuple) and len(output) > 1 else getattr(module, "attention", None)
        if weights is not None and node not in attention:  # the first attention module of the node
            attention[node] = weights.detach().float().cpu()
        elif weights is not None:
            logger.debug("Node %s has more attention modules; %s is not kept", node, inner)

    return hook


def attention_map(output_dir: Path, node: str, head: int, sample: int, query: str) -> dict[str, Any]:
    """One head's attention of one sample, pooled to at most 12 x 12 and scaled to 0..1."""
    file = output_dir / ATTENTION_FILE.format(node=node)
    if not file.is_file():
        raise LookupError(f"Node '{node}' has no attention weights in this inspection")
    weights = np.load(file)  # [B, heads, L, S]
    batch, heads = weights.shape[0], weights.shape[1]
    if not 0 <= sample < batch or not 0 <= head < heads:
        raise InspectionError(f"Choose a sample below {batch} and a head below {heads}")
    rows = weights[sample, head]
    row = rows[0] if query == "cls" else rows.mean(axis=0)
    keys = row.shape[0]
    side = math.isqrt(keys - 1)
    if query == "cls" and side * side == keys - 1 and side > 0:
        row = row[1:]  # the CLS token's attention over the patch tokens
    side = math.isqrt(row.shape[0])
    grid = [side, side] if side * side == row.shape[0] else [1, row.shape[0]]
    values = row.reshape(grid)
    cells = [min(DISPLAY_GRID, grid[0]), min(DISPLAY_GRID, grid[1])]
    pooled = np.array(
        [
            [
                values[
                    r * grid[0] // cells[0] : (r + 1) * grid[0] // cells[0],
                    c * grid[1] // cells[1] : (c + 1) * grid[1] // cells[1],
                ].mean()
                for c in range(cells[1])
            ]
            for r in range(cells[0])
        ]
    )
    top = float(pooled.max())
    scaled = pooled / top if top > 0 else pooled
    return {
        "node": node,
        "head": head,
        "sample": sample,
        "query": query,
        "source_grid": grid,
        "grid": cells,
        "values": [[round(float(v), 4) for v in r] for r in scaled],
        "note": None,
    }


# ---- stored inspections ----------------------------------------------------------------------------------------

INSPECTIONS_DIR = "inspections"
RECORD_FILE = "inspection.json"
INSPECTION_ID = re.compile(r"^in_[0-9a-f]{12}$")
UNFINISHED = ("queued", "running")
INTERRUPTED_ERROR = "The server stopped before this inspection finished; run the batch again"


class InspectionNotFoundError(LookupError):
    pass


class InspectionStore:
    """``<graph folder>/inspections/<id>/``: ``inspection.json`` plus the attention weights of its nodes."""

    def __init__(self, graphs: ModelGraphStore) -> None:
        self.graphs = graphs

    def folder(self, graph_id: str, inspection_id: str) -> Path:
        if not INSPECTION_ID.match(inspection_id):
            raise InspectionNotFoundError(f"Inspection '{inspection_id}' not found")
        return self.graphs.path(graph_id) / INSPECTIONS_DIR / inspection_id

    def new(self, graph_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        record = {
            "id": f"in_{uuid.uuid4().hex[:12]}",
            "status": "queued",
            "duration_ms": None,
            "error": None,
            "nodes": {},
            "edges": [],
            "created_at": datetime.now(UTC).isoformat(),
            **fields,
        }
        self.folder(graph_id, record["id"]).mkdir(parents=True)
        self.write(graph_id, record)
        return record

    def write(self, graph_id: str, record: dict[str, Any]) -> None:
        file = self.folder(graph_id, record["id"]) / RECORD_FILE
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(file)

    def get(self, graph_id: str, inspection_id: str, live: set[str]) -> dict[str, Any]:
        """The record; one left unfinished by a stopped server (not in ``live``) reads as failed."""
        file = self.folder(graph_id, inspection_id) / RECORD_FILE
        if not file.is_file():
            raise InspectionNotFoundError(f"Inspection '{inspection_id}' not found")
        record: dict[str, Any] = json.loads(file.read_text())
        if record["status"] in UNFINISHED and inspection_id not in live:
            record.update(status="failed", error=INTERRUPTED_ERROR)
        return record

    def list(self, graph_id: str, live: set[str]) -> list[dict[str, Any]]:
        root = self.graphs.path(graph_id) / INSPECTIONS_DIR
        if not root.is_dir():
            return []
        records = [self.get(graph_id, d.name, live) for d in root.iterdir() if (d / RECORD_FILE).is_file()]
        return sorted(records, key=lambda r: r["created_at"], reverse=True)
