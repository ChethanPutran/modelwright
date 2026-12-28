"""Simulated power grids after a storm, for the guided project "Lights out": which places still have power?

A place has light when a chain of working places joins it to a power plant, so its own row never tells; the links do.
Deterministic, same contract as ``data``."""

from __future__ import annotations

import json
import random
from collections import deque

GRIDS = 2000
MIN_PLACES, MAX_PLACES = 16, 24
LONGEST_LINE = 8  # links between a lit place and its plant; the template hears 3 links away, so it misses the last ones
BROKEN_SHARE = 0.12
FIELDS = ("plant", "broken")  # the numbers in each row of ``x``
ON, OFF = "light", "dark"


def _links(rng: random.Random, places: list[tuple[float, float]]) -> list[list[int]]:
    """Every place joined to the nearest one before it, and a few more short lines."""

    def far(a: int, b: int) -> float:
        return (places[a][0] - places[b][0]) ** 2 + (places[a][1] - places[b][1]) ** 2

    links = {(min(range(i), key=lambda j: far(i, j)), i) for i in range(1, len(places))}
    pairs = sorted(((a, b) for b in range(len(places)) for a in range(b)), key=lambda p: far(*p))
    links |= set(rng.sample(pairs[: 2 * len(places)], len(places) // 8))
    return [list(link) for link in sorted(links)]


def powered(places: int, links: list[list[int]], plants: set[int], broken: set[int]) -> dict[int, int]:
    """The places with light and how many links away their plant is."""
    joined: dict[int, list[int]] = {n: [] for n in range(places)}
    for a, b in links:
        joined[a].append(b)
        joined[b].append(a)
    found = dict.fromkeys(sorted(plants - broken), 0)
    queue = deque(found)
    while queue:
        here = queue.popleft()
        for there in joined[here]:
            if there not in found and there not in broken:
                found[there] = found[here] + 1
                queue.append(there)
    return found


def grid(rng: random.Random) -> dict[str, object]:
    """One grid: a row per place, the links, and whether each place has light."""
    while True:
        count = rng.randint(MIN_PLACES, MAX_PLACES)
        links = _links(rng, [(rng.random(), rng.random()) for _ in range(count)])
        plants = {rng.randrange(count)}
        broken = {n for n in range(count) if n not in plants and rng.random() < BROKEN_SHARE}
        light = powered(count, links, plants, broken)
        if max(light.values()) <= LONGEST_LINE:
            break
    rows = [[int(n in plants), int(n in broken)] for n in range(count)]
    return {"x": rows, "edges": links, "light": [ON if n in light else OFF for n in range(count)]}


def grids_jsonl(seed: int = 53) -> tuple[str, bytes]:
    rng = random.Random(seed)
    return "power_grids.jsonl", "".join(json.dumps(grid(rng)) + "\n" for _ in range(GRIDS)).encode()
