"""Incremental validation (NodeCache): results equal a full validation on edited graphs, and only affected nodes re-run."""

from __future__ import annotations

import copy
import random
from typing import Any

from fastapi.testclient import TestClient
from tests.api.studio_app import studio_app

from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.validator import NodeCache, analyze, downstream_nodes, report

CHAIN = 6
WIDTHS = [8 + 2 * i for i in range(CHAIN + 1)]  # distinct per node, so no two nodes share a cache entry


def _doc() -> dict[str, Any]:
    nodes = [
        {
            "id": f"n{i}",
            "uid": f"n{i}",
            "op": "core.nn.Linear@1",
            "params": {"in_features": WIDTHS[i], "out_features": WIDTHS[i + 1]},
        }
        for i in range(CHAIN)
    ]
    edges = [{"src": "$in:x", "dst": "n0:x"}]
    edges += [{"src": f"n{i}:out", "dst": f"n{i + 1}:x"} for i in range(CHAIN - 1)]
    edges.append({"src": f"n{CHAIN - 1}:out", "dst": "$out:y"})
    return {
        "name": "inc",
        "symbols": {"B": {"example": 2}},
        "submodels": {"model": {"definition": "Model"}},
        "definitions": {
            "Model": {
                "inputs": [{"name": "x", "type": {"dtype": "float32", "shape": ["B", WIDTHS[0]]}}],
                "outputs": [{"name": "y"}],
                "nodes": nodes,
                "edges": edges,
            }
        },
    }


def _edit(doc: dict[str, Any], rng: random.Random) -> None:
    model = doc["definitions"]["Model"]
    node = rng.choice(model["nodes"])
    kind = rng.choice(["out", "in", "op", "bogus", "rewire", "drop_edge"])
    if kind == "out":
        node["params"]["out_features"] = rng.choice([4, 8, 16])
    elif kind == "in":
        node["params"]["in_features"] = rng.choice([4, 8, 16])
    elif kind == "op":
        node["op"] = rng.choice(["core.nn.Linear@1", "core.nn.ReLU@1", "core.nn.Nope@1"])
        if node["op"] == "core.nn.ReLU@1":
            node["params"] = {}
        elif node["op"] == "core.nn.Linear@1":
            node["params"] = {"in_features": rng.choice(WIDTHS), "out_features": rng.choice(WIDTHS)}
    elif kind == "bogus":
        node["params"]["out_features"] = -1
    elif kind == "rewire" and len(model["edges"]) > 2:
        edge = rng.choice(model["edges"][1:-1])
        edge["src"] = f"n{rng.randrange(CHAIN)}:out"
    elif kind == "drop_edge" and len(model["edges"]) > 2:
        model["edges"].pop(rng.randrange(1, len(model["edges"])))


def test_incremental_results_equal_full_validation_on_random_edits() -> None:
    rng = random.Random(7)
    doc = _doc()
    cache = NodeCache()
    reuse_seen = False
    for step in range(60):
        _edit(doc, rng)
        package = ModelPackage.model_validate(copy.deepcopy(doc))
        full = report(analyze(package))
        incremental = report(analyze(package, cache=cache))
        assert incremental == full, f"step {step}"
        reuse_seen = reuse_seen or bool(cache.reused)
    assert reuse_seen


def test_only_the_edited_node_and_changed_downstream_types_are_rechecked() -> None:
    doc = _doc()
    cache = NodeCache()
    analyze(ModelPackage.model_validate(copy.deepcopy(doc)), cache=cache)
    assert cache.evaluated == [f"n{i}" for i in range(CHAIN)] and cache.reused == []
    # Same output width: the type reaching n3 is unchanged, so only n2 re-runs.
    doc["definitions"]["Model"]["nodes"][2]["params"]["out_features"] = WIDTHS[3]
    analyze(ModelPackage.model_validate(copy.deepcopy(doc)), cache=cache)
    assert cache.evaluated == [] and len(cache.reused) == CHAIN
    # A wider n2 changes what n3 sees (n3 now fails); n4 and n5 get no input and are skipped.
    doc["definitions"]["Model"]["nodes"][2]["params"]["out_features"] = 99
    result = report(analyze(ModelPackage.model_validate(copy.deepcopy(doc)), cache=cache))
    assert cache.evaluated == ["n2", "n3"] and cache.reused == ["n0", "n1"]
    assert not result["valid"]
    package = ModelPackage.model_validate(copy.deepcopy(doc))
    assert downstream_nodes(package, ["n2"]) == ["n2", "n3", "n4", "n5"]
    assert set(cache.evaluated) <= set(downstream_nodes(package, ["n2"]))


def test_a_changed_symbol_example_clears_the_cache() -> None:
    doc = _doc()
    cache = NodeCache()
    analyze(ModelPackage.model_validate(copy.deepcopy(doc)), cache=cache)
    doc["symbols"]["B"]["example"] = 5
    full = report(analyze(ModelPackage.model_validate(copy.deepcopy(doc))))
    incremental = report(analyze(ModelPackage.model_validate(copy.deepcopy(doc)), cache=cache))
    assert incremental == full
    assert "n0" not in cache.reused


def test_validate_route_with_a_cache_key_matches_a_plain_validate(tmp_path: Any, monkeypatch: Any) -> None:
    client = TestClient(studio_app(tmp_path, monkeypatch))
    url = "/api/v1/model-studio/validate"
    doc = _doc()
    first = client.post(url, json={"package": doc, "cache_key": "session-1"}).json()
    assert first["incremental"]["reused"] == [] and len(first["incremental"]["evaluated"]) == CHAIN
    doc["definitions"]["Model"]["nodes"][2]["params"]["out_features"] = 99
    edited = client.post(url, json={"package": doc, "cache_key": "session-1", "changed_nodes": ["n2"]}).json()
    plain = client.post(url, json={"package": doc}).json()
    assert "incremental" not in plain
    assert edited["incremental"]["evaluated"] == ["n2", "n3"]
    assert edited["incremental"]["reused"] == ["n0", "n1"]
    assert edited["incremental"]["downstream_of_changed"] == ["n2", "n3", "n4", "n5"]
    edited.pop("incremental")
    assert edited == plain
    other_project = client.post(url, json={"package": doc, "cache_key": "session-1"}, headers={"x-project-id": "p2"})
    assert other_project.json()["incremental"]["reused"] == []  # the key is scoped to the project
