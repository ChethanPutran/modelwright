"""Compare two runs step by step (D22 §5): which steps were configured differently, and which only differ because
something upstream did.

A step is ``changed`` when its config hash differs, ``added`` or ``removed`` when only one run has it, and ``inherited``
when its own configuration is the same but an upstream step changed (so its inputs, and so its result, differ).
``first_changed`` is the earliest changed step in dependency order: where to look first.
"""

from __future__ import annotations

from typing import Any

from backend.core.pipeline.engine.job_view import SECRET_KEYS

SAME, CHANGED, ADDED, REMOVED, INHERITED = "same", "changed", "added", "removed", "inherited"


def _public(settings: Any) -> dict[str, Any]:
    if not isinstance(settings, dict):
        return {}
    return {k: v for k, v in settings.items() if not any(s in str(k).lower() for s in SECRET_KEYS)}


def setting_changes(a: dict[str, Any], b: dict[str, Any]) -> list[dict[str, Any]]:
    """The settings that differ, by key (credential-like keys are left out): ``{key, a, b}``, ``a``/``b`` None if absent."""
    left, right = _public(a), _public(b)
    return [
        {"key": key, "a": left.get(key), "b": right.get(key)}
        for key in sorted(set(left) | set(right))
        if left.get(key) != right.get(key)
    ]


def _steps(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(s["node_id"]): s for s in snapshot.get("steps") or [] if isinstance(s, dict) and s.get("node_id")}


def _order(a: dict[str, dict[str, Any]], b: dict[str, dict[str, Any]]) -> list[str]:
    """Node ids, each after the steps it depends on in either run (document order among equals)."""
    ids = [*a, *(n for n in b if n not in a)]
    deps = {
        n: {*(a.get(n, {}).get("depends_on") or []), *(b.get(n, {}).get("depends_on") or [])} & set(ids) for n in ids
    }
    done: list[str] = []
    while len(done) < len(ids):
        ready = [n for n in ids if n not in done and deps[n] <= set(done)]
        if not ready:  # a cycle cannot be saved, but never loop on bad data
            ready = [n for n in ids if n not in done][:1]
        done.append(ready[0])
    return done


def diff_runs(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """``RunDiff``: the two runs' origin and every step's difference, in dependency order."""
    left, right = _steps(a), _steps(b)
    order = _order(left, right)
    status: dict[str, str] = {}
    for node in order:
        if node not in right:
            status[node] = REMOVED
        elif node not in left:
            status[node] = ADDED
        elif left[node].get("config_hash") != right[node].get("config_hash") or left[node].get("type") != right[
            node
        ].get("type"):
            status[node] = CHANGED
        else:
            upstream = {*(left[node].get("depends_on") or []), *(right[node].get("depends_on") or [])}
            status[node] = INHERITED if any(status.get(u) not in (None, SAME) for u in upstream) else SAME
    steps = []
    for node in order:
        one, two = left.get(node, {}), right.get(node, {})
        steps.append(
            {
                "node_id": node,
                "name": str(two.get("name") or one.get("name") or node),
                "type": str(two.get("type") or one.get("type") or ""),
                "status": status[node],
                "changes": setting_changes(one.get("settings") or {}, two.get("settings") or {})
                if status[node] == CHANGED
                else [],
                "fingerprint_a": one.get("fingerprint"),
                "fingerprint_b": two.get("fingerprint"),
            }
        )
    return {
        "a": _header(a),
        "b": _header(b),
        "first_changed": next((n for n in order if status[n] in (CHANGED, ADDED, REMOVED)), None),
        "steps": steps,
    }


def _header(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        "execution_id": str(snapshot.get("execution_id")),
        "number": snapshot.get("run_number"),
        "pipeline_revision": snapshot.get("pipeline_revision"),
        "recipe_binding": snapshot.get("recipe_binding"),
        "definition_hash": snapshot.get("definition_hash"),
    }
