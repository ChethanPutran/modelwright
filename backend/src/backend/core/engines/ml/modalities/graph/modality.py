"""The graph-data modality (nodes and edges), as registered in `backend.core.engines.ml.modalities.MODALITIES`.

Input is a folder ``root/<class>/<graph>`` with one graph per file, as ``.json`` (``{"nodes": N, "edges": [[u, v],
...], "x": [[...], ...]}``: ``nodes`` may be omitted when ``x`` is given; ``x`` holds optional node features) or as an
edge list (``.edges``, ``.txt``, ``.csv``: ``u v`` per line, ``#`` comments). Edges are undirected. The featurize
stage writes one table row of graph-level descriptors per graph, which the tabular reader and tabular graphs train
on, with plain PyTorch and no ``torch_geometric``:

- size: ``n_nodes``, ``n_edges``, ``density``, ``components`` (union-find) and ``largest_component`` share;
- degrees: mean, std, max, and a ``deg_hist_*`` histogram (degrees 0..``radial_bins``-1, the last bin is "or more");
- ``triangles_per_node`` (a clustering signal); no spectral solve, so it
  stays fast on large graphs;
- with node features: ``x_mean_*`` and ``x_std_*`` per feature column (graphs must agree on the width).

A graph network (``pack.gnn`` components) reads the graphs themselves: ``graph_records`` turns the folder into records
with ``x``, ``edges`` and ``label`` for the ``records`` program.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.engines.ml.modalities import Modality
from backend.core.engines.ml.modalities.data import DataError
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from backend.core.engines.ml.runtime.records import CorpusError, load_records

GRAPH_SUFFIXES = {".json", ".edges", ".txt", ".csv"}
LABEL = "label"  # the target field of a graph read from a class folder
MIN_CLASSES = 2
PAIR = 2  # a node index pair
MAX_NODES = 200_000
_SEPARATORS = re.compile(r"[,\s;]+")


def read_graph(path: Path) -> tuple[int, np.ndarray, np.ndarray | None]:
    """``(node count, edges as an (E, 2) int array without self loops or repeats, node features or None)``."""
    try:
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("expected an object with nodes and edges")
            x = np.asarray(data["x"], dtype=np.float64) if data.get("x") is not None else None
            edges = np.asarray(data.get("edges") or [], dtype=np.int64).reshape(-1, 2)
            nodes = int(data["nodes"]) if data.get("nodes") is not None else (len(x) if x is not None else 0)
        else:
            pairs = []
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.split("#", 1)[0].strip()
                parts = [p for p in _SEPARATORS.split(line) if p]
                if len(parts) >= PAIR:
                    pairs.append((int(parts[0]), int(parts[1])))
            edges = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
            nodes, x = 0, None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DataError(f"{path.name} cannot be read as a graph: {exc}") from exc
    if len(edges) and edges.min() < 0:
        raise DataError(f"{path.name} has a negative node index")
    nodes = max(nodes, int(edges.max()) + 1 if len(edges) else 0)
    if nodes < 1 or nodes > MAX_NODES:
        raise DataError(f"{path.name} has {nodes} nodes; graphs need 1 to {MAX_NODES}")
    if x is not None and (x.ndim != PAIR or len(x) != nodes):
        raise DataError(f"{path.name}: x must have one row per node ({nodes})")
    edges = edges[edges[:, 0] != edges[:, 1]]
    edges = np.unique(np.sort(edges, axis=1), axis=0) if len(edges) else edges
    return nodes, edges, x


def graph_files(root: Path) -> list[tuple[Path, str]]:
    """(file, class) pairs under ``root/<class>/``; at least two classes."""
    if not root.is_dir():
        raise DataError(f"Graph folder not found: {root} (expected root/<class>/<graph>.json)")
    items = [
        (f, d.name)
        for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
        for f in sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in GRAPH_SUFFIXES)
    ]
    classes = {c for _, c in items}
    if not items:
        raise DataError(f"{root} has no graphs (expected root/<class>/<graph>.json or an edge list)")
    if len(classes) < MIN_CLASSES:
        raise DataError(f"{root} needs at least {MIN_CLASSES} class folders of graphs (found {len(classes)})")
    return items


def graph_records(root: Path) -> list[dict[str, Any]]:
    """A folder of graphs as records with ``x`` (a row per node; a single 1 when the graphs have no node features),
    ``edges`` and ``label``."""
    records = []
    for file, label in graph_files(root):
        nodes, edges, x = read_graph(file)
        rows = x.tolist() if x is not None else [[1.0]] * nodes
        records.append({"x": rows, "edges": edges.reshape(-1, PAIR).tolist(), "label": label})
    return records


def labelled_records(path: str | Path, target: str) -> list[dict[str, Any]]:
    """The records of a dataset; of a folder with one sub-folder of graph files per class, a record per graph."""
    root = Path(path)
    folder = root.is_dir() and target == LABEL and any(d.is_dir() for d in root.iterdir())
    try:
        records = load_records(path)
        if not folder or (records and target in records[0]):
            return records
    except CorpusError:
        if not folder:
            raise
    return graph_records(root)


def _components(nodes: int, edges: np.ndarray) -> list[int]:
    parent = list(range(nodes))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for u, v in edges.tolist():
        parent[find(u)] = find(v)
    sizes: dict[int, int] = {}
    for n in range(nodes):
        root = find(n)
        sizes[root] = sizes.get(root, 0) + 1
    return sorted(sizes.values(), reverse=True)


def _triangles(nodes: int, edges: np.ndarray) -> int:
    neighbours: list[set[int]] = [set() for _ in range(nodes)]
    for u, v in edges.tolist():
        neighbours[u].add(v)
        neighbours[v].add(u)
    return sum(len(neighbours[u] & neighbours[v]) for u, v in edges.tolist()) // 3


def describe(nodes: int, edges: np.ndarray, x: np.ndarray | None, degree_bins: int) -> dict[str, float]:
    """The graph-level descriptors (see the module docstring)."""
    degree = np.bincount(edges.reshape(-1), minlength=nodes) if len(edges) else np.zeros(nodes, dtype=np.int64)
    sizes = _components(nodes, edges)
    possible = nodes * (nodes - 1) / 2
    out: dict[str, float] = {
        "n_nodes": float(nodes),
        "n_edges": float(len(edges)),
        "density": float(len(edges) / possible) if possible else 0.0,
        "components": float(len(sizes)),
        "largest_component": sizes[0] / nodes,
        "deg_mean": float(degree.mean()),
        "deg_std": float(degree.std()),
        "deg_max": float(degree.max()),
        "triangles_per_node": _triangles(nodes, edges) / nodes,
    }
    hist = np.bincount(np.minimum(degree, degree_bins - 1), minlength=degree_bins)
    out.update({f"deg_hist_{i}": float(v) / nodes for i, v in enumerate(hist)})
    if x is not None:
        out.update({f"x_mean_{j}": float(v) for j, v in enumerate(x.mean(axis=0))})
        out.update({f"x_std_{j}": float(v) for j, v in enumerate(x.std(axis=0))})
    return out


def featurize(
    dataset_path: str,
    output_dir: Path,
    config: FeaturizeConfig,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """The featurize stage for graphs: a ``features.csv`` with one row of descriptors per graph."""
    report = report or (lambda p, m: None)
    root = Path(dataset_path)
    items = graph_files(root)
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for i, (file, label) in enumerate(items):
        nodes, edges, x = read_graph(file)
        rows.append(
            {**describe(nodes, edges, x, config.radial_bins), "label": label}
        )
        counts[label] = counts.get(label, 0) + 1
        report(5 + 90 * (i + 1) / len(items), f"Graph {i + 1}/{len(items)}")
    widths = {tuple(k for k in r if k.startswith("x_mean_")) for r in rows}
    if len(widths) > 1:
        raise DataError("The graphs' node features differ in width (or some graphs have none)")
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "features.csv"
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    features = [k for k in rows[0] if k != "label"]
    return {
        "output_path": str(out_path),
        "stats": {"graphs": len(items), "classes": counts, "features": len(features)},
        "summary": f"{len(items)} graphs in {len(counts)} classes as {len(features)} descriptors",
    }


GRAPH = Modality(name="graph", label="Graph", featurize=featurize)
