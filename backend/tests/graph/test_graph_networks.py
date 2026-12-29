"""The ``modelwright-graph`` plugin's networks: the layers of ``pack.gnn``, their templates, and the records program on graphs (one answer per node
or per graph) through training, evaluation and the generated server."""

from __future__ import annotations

import copy
import json
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from first_party_plugins import registered, use
from model_studio.test_graph_model_stages import _server

from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.serving.deploy import build_context, usage
from backend.core.engines.ml.training.programs import ProgramParams, run_program
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.records_program import RecordsError
from backend.core.engines.model_studio.trainer import build_module
from backend.core.engines.model_studio.validator import analyze

use("modelwright-graph")
from modelwright_graph.components import HELPERS
from modelwright_graph.templates import graph_transformer, node_classifier


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[None]:
    with registered("modelwright-graph"):
        yield


NODE_MAP = "adj:edges"
GRAPH_MAP = "adj:edges|mask:x"


def _model(package: dict[str, Any]) -> torch.nn.Module:
    torch.manual_seed(0)
    return build_module(analyze(ModelPackage.model_validate(package)))[0].build_model().eval()


def _graph(nodes: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A random graph of ``nodes`` nodes, padded to the templates' 24."""
    g = torch.Generator().manual_seed(seed)
    x, adj, mask = torch.zeros(1, 24, 2), torch.zeros(1, 24, 24), torch.zeros(1, 24)
    links = (torch.rand(nodes, nodes, generator=g) < 0.3).float().triu(1)
    x[0, :nodes], adj[0, :nodes, :nodes], mask[0, :nodes] = torch.rand(nodes, 2, generator=g), links + links.T, 1
    return x, adj, mask


def test_node_order_does_not_matter_and_padding_is_not_heard() -> None:
    x, adj, mask = _graph(10)
    order = torch.cat([torch.randperm(10, generator=torch.Generator().manual_seed(1)), torch.arange(10, 24)])
    noisy = x.clone()
    noisy[0, 10:] = 5.0  # what stands in the padding
    with torch.no_grad():
        nodes, whole = _model(node_classifier()), _model(graph_transformer())
        out = nodes(x, adj)
        assert torch.allclose(nodes(x[:, order], adj[:, order][:, :, order]), out[:, order], atol=1e-5)
        assert torch.allclose(nodes(noisy, adj)[0, :10], out[0, :10], atol=1e-5)
        out = whole(x, adj, mask)
        assert torch.allclose(whole(x[:, order], adj[:, order][:, :, order], mask[:, order]), out, atol=1e-5)
        assert torch.allclose(whole(noisy, adj, mask), out, atol=1e-5)
        assert not torch.allclose(whole(x, torch.zeros_like(adj), mask), out, atol=1e-3)  # the links count


def test_the_graph_transformer_knows_how_far_apart_nodes_are() -> None:
    scope: dict[str, Any] = {"torch": torch, "nn": torch.nn}
    exec(HELPERS["MgirGraphTransformerLayer"], scope)
    layer = scope["MgirGraphTransformerLayer"](4, 2, 8, max_hops=3)
    path = torch.zeros(1, 7, 7)
    for a in range(5):  # 0-1-2-3-4-5, and node 6 alone
        path[0, a, a + 1] = path[0, a + 1, a] = 1
    assert layer.hops(path)[0, 0].tolist() == [0, 1, 2, 3, 4, 4, 4]  # further than 3 links, or not joined: 4


def _line(rng: random.Random) -> dict[str, Any]:
    """A line of places with a plant at one end: those before the first broken one have light."""
    n = rng.randint(3, 6)
    broken = rng.randint(1, n)
    rows = [[int(i == 0), int(i == broken)] for i in range(n)]
    light = ["light" if i < broken else "dark" for i in range(n)]
    return {"x": rows, "edges": [[i, i + 1] for i in range(n - 1)], "light": light}


def _write(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def _train(tmp_path: Path, package: dict[str, Any], data: Path, epochs: int = 15, **options: Any) -> dict[str, Any]:
    return run_program(
        ProgramParams(
            program="records",
            package=package,
            dataset_path=str(data),
            output_dir=str(tmp_path / "model"),
            num_epochs=epochs,
            batch_size=16,
            learning_rate=5e-3,
            validation_split=0.2,
            device="cpu",
            options=options,
        )
    )


def test_a_model_that_answers_for_every_node_trains_evaluates_and_serves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = random.Random(0)
    data = _write(tmp_path / "grids.jsonl", [_line(rng) for _ in range(200)])
    package = node_classifier()
    result = _train(tmp_path, package, data, target_field="light", input_map=NODE_MAP)
    assert result["metrics"]["val_accuracy"] > 0.9
    model = str(tmp_path / "model")
    spec = json.loads((tmp_path / "model" / "spec.json").read_text())
    assert spec["level"] == "node" and [i["encoding"] for i in spec["inputs"]] == ["nodes", "edges"]

    report = evaluate_graph_model(model, str(data))
    held_out = [r for r in map(json.loads, data.read_text().splitlines())]
    assert report["split"] == "validation" and report["classes"] == ["dark", "light"]
    assert 40 * 3 <= report["metrics"]["evaluated_samples"] <= 40 * 6 < sum(len(r["x"]) for r in held_out)  # nodes
    assert report["metrics"]["accuracy"] == pytest.approx(result["metrics"]["val_accuracy"], abs=1e-4)

    assert '"edges": [[0, 1]]' in usage("http://localhost:9000", model)["predict"]
    client = _server(build_context(model, tmp_path / "ctx"), monkeypatch)
    line = {"x": [[1, 0], [0, 0], [0, 1], [0, 0]], "edges": [[0, 1], [1, 2], [2, 3]]}
    answer = client.post("/predict", json={"records": [line]})
    assert answer.status_code == 200, answer.text
    [found] = answer.json()["predictions"]
    assert [n["label"] for n in found["nodes"]] == ["light", "light", "dark", "dark"]
    for wrong in (
        {**line, "edges": [[0, 9]]},
        {**line, "edges": [["a", "b"]]},
        {"x": 3, "edges": []},
        {"x": line["x"]},
    ):
        assert client.post("/predict", json={"records": [wrong]}).status_code == 400, wrong


def test_a_folder_of_graph_files_trains_a_model_that_answers_per_graph(tmp_path: Path) -> None:
    rng = random.Random(0)
    for kind in ("ring", "star"):
        (tmp_path / "graphs" / kind).mkdir(parents=True)
        for i in range(40):
            n = rng.randint(5, 12)
            links = [[a, (a + 1) % n] for a in range(n)] if kind == "ring" else [[0, a] for a in range(1, n)]
            (tmp_path / "graphs" / kind / f"{i}.json").write_text(json.dumps({"nodes": n, "edges": links}))
    package = copy.deepcopy(graph_transformer())
    definition = package["definitions"]["Model"]
    definition["inputs"][0]["type"]["shape"][-1] = 1  # these graphs have no node features: a 1 for each node
    definition["nodes"][0]["params"]["in_features"] = 1
    result = _train(tmp_path, package, tmp_path / "graphs", input_map=GRAPH_MAP)
    assert result["metrics"]["val_accuracy"] == 1.0
    report = evaluate_graph_model(str(tmp_path / "model"), str(tmp_path / "graphs"))
    assert report["metrics"]["evaluated_samples"] == 16 and report["metrics"]["accuracy"] == 1.0
    gm = graph_runtime.load(str(tmp_path / "model"))
    star = {"x": [[1.0]] * 6, "edges": [[0, a] for a in range(1, 6)]}
    assert gm.predict_records([star])[0]["label"] == "star"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"light": ["light"]}, "one target for each of its 3 nodes"),
        ({"edges": [[0, 7]]}, "links node 7, which 'x' does not have"),
        ({"edges": [[0, 99]]}, "links node 99"),
        ({"x": [[1, 0]] * 30, "light": ["light"] * 30}, "at most 24"),
    ],
)
def test_records_that_do_not_fit_are_named(tmp_path: Path, change: dict[str, Any], message: str) -> None:
    line = {"x": [[1, 0], [0, 0], [0, 1]], "edges": [[0, 1], [1, 2]], "light": ["light", "light", "dark"]}
    data = _write(tmp_path / "grids.jsonl", [line, {**line, **change}])
    with pytest.raises(RecordsError, match=message):
        _train(tmp_path, node_classifier(), data, target_field="light", input_map=NODE_MAP)


def test_the_answer_level_must_match_the_graph(tmp_path: Path) -> None:
    line = {"x": [[1, 0], [0, 0]], "edges": [[0, 1]], "light": "yes"}
    data = _write(tmp_path / "grids.jsonl", [line, {**line, "light": "no"}])
    with pytest.raises(RecordsError, match="target per record"):
        _train(tmp_path, node_classifier(), data, target_field="light", input_map=NODE_MAP)
