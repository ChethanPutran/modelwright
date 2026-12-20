"""Which artifacts are out of date (D22 §6.5): an edge records the content hash its input had when the step ran, and
that is compared with what the input is now.

- ``current``: every recorded input hash still matches, all the way up.
- ``stale``: an input changed since this artifact was made, or one of its inputs is itself stale.
- ``unknown``: an input was not hashed when the step ran, or is not on this machine now.

``stale`` says *something changed*, not whether the artifact still works; telling breaking from compatible changes
needs the artifact contracts of phase 4. Pure functions over a lineage graph and a ``{uri: sha256 | None}`` map, so
they can be tested without files.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from backend.core.platform.storage.content_hash import content_sha256

logger = logging.getLogger(__name__)

CURRENT, STALE, UNKNOWN = "current", "stale", "unknown"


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


def with_status(graph: dict[str, Any], now: dict[str, str | None]) -> dict[str, Any]:
    """The lineage graph (direction ``down`` from ``graph["uri"]``) with a ``status`` on every edge and node.

    An edge's status compares the hash it recorded for its source with ``now``. A node is ``stale`` when any edge
    into it is stale or comes from a stale node, ``unknown`` when none is stale but one is unknown, else ``current``.
    ``changed`` on a node lists the inputs whose content differs from what the artifact was made from.
    """
    edges = [dict(e, status=classify(e.get("src_sha256"), now.get(e["src"]))) for e in graph.get("edges", [])]
    node_status: dict[str, str] = {}
    changed: dict[str, set[str]] = {}
    for _ in range(len(edges) + 1):  # fixpoint over the chain of derived artifacts; a lineage graph has no cycles
        before = dict(node_status)
        for edge in edges:
            dst, src = edge["dst"], edge["src"]
            inherited = STALE if node_status.get(src) == STALE else None
            level = inherited or edge["status"]
            current = node_status.get(dst, CURRENT)
            order = {CURRENT: 0, UNKNOWN: 1, STALE: 2}
            node_status[dst] = level if order[level] > order[current] else current
            if edge["status"] == STALE:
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
