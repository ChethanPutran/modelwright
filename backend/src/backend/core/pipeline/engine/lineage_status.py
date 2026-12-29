"""Which artifacts are out of date (D22 §6.5): an edge records the content hash its input had when the step ran, and
that is compared with what the input is now.

- ``current``: every recorded input hash still matches, all the way up.
- ``stale``: an input changed since this artifact was made (its contract still holds, or none was recorded), or one of
  its inputs is itself stale or invalid.
- ``invalid``: an input it was made from changed in a way that breaks it (a column removed, the vocabulary changed;
  ``contracts.compare``). Only the direct dependant is invalid; what was made from it is ``stale``.
  A model graph named by its revision (``mg_..@sha256:..``) is always ``current``: a revision never changes.
- ``unknown``: an input was not hashed when the step ran, or is not on this machine now.

Pure functions over a lineage graph, a ``{uri: sha256 | None}`` map and a way to read a contract now, so they can be
tested without files.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.platform.storage.content_hash import content_sha256
from backend.core.platform.storage.contracts import BREAKING, compare, contract_of

logger = logging.getLogger(__name__)

CURRENT, UNKNOWN, STALE, INVALID = "current", "unknown", "stale", "invalid"
_ORDER = {CURRENT: 0, UNKNOWN: 1, STALE: 2, INVALID: 3}


def classify(recorded: str | None, now: str | None) -> str:
    if not recorded or not now:
        return UNKNOWN
    return CURRENT if recorded == now else STALE


def current_hashes(uris: set[str]) -> dict[str, str | None]:
    """The content hash each local artifact has now; None for one that is not a local file or folder."""
    found: dict[str, str | None] = {}
    for uri in uris:
        try:
            found[uri] = content_sha256(Path(uri).expanduser()) if uri.startswith(("/", "~", ".", "var")) else None
        except OSError as exc:
            logger.warning("Could not hash %s: %s", uri, exc)
            found[uri] = None
    return found


def contract_now(uri: str, kind: str | None) -> dict[str, Any] | None:
    """The contract the local artifact at ``uri`` has now (None if unreadable or not a local path)."""
    if not kind or not uri.startswith(("/", "~", ".", "var")):
        return None
    return contract_of(Path(uri).expanduser(), kind)


def with_status(
    graph: dict[str, Any],
    now: dict[str, str | None],
    read_contract: Callable[[str, str | None], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """The lineage graph (direction ``down`` from ``graph["uri"]``) with a ``status`` on every edge and node.

    An edge's status compares the hash it recorded for its source with ``now``. When they differ and a contract was
    recorded, the contract now (``read_contract(uri, kind)``) is compared with it: a breaking change makes the edge
    ``invalid``, any other change ``stale``; the comparison is the edge's ``change``. A node takes the worst status of
    the edges into it, and an artifact made from a stale or invalid one is ``stale``. ``changed_inputs`` lists the inputs
    whose content differs from what the artifact was made from.
    """
    kinds = {n["uri"]: n.get("kind") for n in graph.get("nodes", [])}
    edges = []
    for e in graph.get("edges", []):
        pinned = kinds.get(e["src"]) == "model_graph" and "@sha256:" in e["src"]
        status = CURRENT if pinned else classify(e.get("src_sha256"), now.get(e["src"]))
        change = None
        if status == STALE and read_contract is not None and e.get("src_contract"):
            change = compare(e["src_contract"], read_contract(e["src"], kinds.get(e["src"])))
            if change["result"] == BREAKING:
                status = INVALID
        edges.append({**e, "status": status, **({"change": change} if change else {})})
    node_status: dict[str, str] = {}
    changed: dict[str, set[str]] = {}
    for _ in range(len(edges) + 1):  # fixpoint over the chain of derived artifacts; a lineage graph has no cycles
        before = dict(node_status)
        for edge in edges:
            dst, src = edge["dst"], edge["src"]
            inherited = node_status.get(src) in (STALE, INVALID)
            level = max(edge["status"], STALE if inherited else CURRENT, key=_ORDER.__getitem__)
            current = node_status.get(dst, CURRENT)
            node_status[dst] = level if _ORDER[level] > _ORDER[current] else current
            if edge["status"] in (STALE, INVALID):
                changed.setdefault(dst, set()).add(src)
            elif inherited:
                changed.setdefault(dst, set()).update(changed.get(src, {src}))
        if node_status == before:
            break
    nodes = [
        {**n, "status": node_status.get(n["uri"], CURRENT), "changed_inputs": sorted(changed.get(n["uri"], set()))}
        for n in graph.get("nodes", [])
    ]
    return {**graph, "nodes": nodes, "edges": edges}
