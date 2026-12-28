"""Generated small networks for the sample "Rings, trees and communities". Deterministic, no network access."""

from __future__ import annotations

import json
import random
from collections.abc import Callable

from backend.core.features.samples.data_media import _archive

GRAPHS_PER_CLASS = 150

Edges = list[tuple[int, int]]


def _ring(rng: random.Random, n: int) -> Edges:
    return [(i, (i + 1) % n) for i in range(n)]


def _tree(rng: random.Random, n: int) -> Edges:
    return [(rng.randrange(i), i) for i in range(1, n)]


def _communities(rng: random.Random, n: int) -> Edges:
    """Two groups with many links inside and one between them."""
    half = n // 2
    groups = (range(half), range(half, n))
    inside = [(a, b) for group in groups for a in group for b in group if a < b and rng.random() < 0.6]  # noqa: PLR2004
    return [*inside, (0, half)]


NETWORKS: dict[str, Callable[[random.Random, int], Edges]] = {
    "communities": _communities,
    "ring": _ring,
    "tree": _tree,
}


def networks_zip(seed: int = 41) -> tuple[str, bytes]:
    """Graphs ``networks/<communities|ring|tree>/<n>.json`` of 8 to 24 nodes, each with one random extra link."""
    rng = random.Random(seed)
    files = {}
    for name, make in NETWORKS.items():
        for i in range(GRAPHS_PER_CLASS):
            n = rng.randint(8, 24)
            a, b = rng.sample(range(n), 2)
            edges = [*make(rng, n), (a, b)]
            files[f"networks/{name}/{i:03d}.json"] = json.dumps({"nodes": n, "edges": edges}).encode()
    return _archive("networks.zip", files)
