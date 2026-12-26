"""Library-backed nodes (D2): imported layers with no component are rebuilt from their library class, so the imported
graph computes exactly what the library model does, its weights bind and it trains."""

from __future__ import annotations

import types
from typing import Any

import pytest
import torch

from backend.core.engines.model_import.analyse import trace_graph
from backend.core.engines.model_import.builders import build_huggingface
from backend.core.engines.model_import.weights import bind_state
from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.validator import analyze

transformers = pytest.importorskip("transformers")

BERT = {
    "model_type": "bert",
    "architectures": ["BertModel"],
    "vocab_size": 100,
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "intermediate_size": 64,
    "max_position_embeddings": 64,
}
VIT = {
    "model_type": "vit",
    "architectures": ["ViTModel"],
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "intermediate_size": 64,
    "image_size": 32,
    "patch_size": 8,
}


def library_model(config: dict[str, Any]) -> Any:
    """The same model as the import, built normally with seeded random weights."""
    settings = {k: v for k, v in config.items() if k not in ("model_type", "architectures")}
    cfg = transformers.CONFIG_MAPPING[config["model_type"]].from_dict(settings)
    torch.manual_seed(0)
    return getattr(transformers, config["architectures"][0])(cfg).eval()


def imported(config: dict[str, Any], reference: Any) -> tuple[Any, Any]:
    """The imported graph's module with the reference's weights bound, and the graph."""
    graph = trace_graph(build_huggingface(f"acme/{config['model_type']}", config))
    a = analyze(ModelPackage.model_validate(graph.package))
    assert not a.errors, [d.message for d in a.errors]
    module = types.ModuleType("imported")
    exec(compile(generate(a)["files"]["model.py"], "<imported>", "exec"), module.__dict__)
    model = module.build_model().eval()
    state, counts = bind_state(reference.state_dict(), graph.bindings)
    assert counts["missing"] == counts["mismatched"] == 0
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and not [k for k in missing if not k.endswith(("position_ids", "token_type_ids"))]
    return model, graph


@pytest.mark.parametrize(
    ("config", "inputs"),
    [
        (BERT, lambda: torch.randint(0, 100, (2, 12))),
        (VIT, lambda: torch.rand(2, 3, 32, 32)),
    ],
    ids=["bert", "vit"],
)
def test_imported_graph_equals_the_library_model(config: dict[str, Any], inputs: Any) -> None:
    reference = library_model(config)
    model, graph = imported(config, reference)
    assert graph.library_nodes > 0 and graph.opaque_nodes == 0
    x = inputs()
    with torch.no_grad():
        expected = reference(x).last_hidden_state
        got = model(x)
    got = got[0] if isinstance(got, tuple) else got
    assert torch.allclose(got, expected, atol=1e-5), float((got - expected).abs().max())


def test_an_imported_graph_with_library_nodes_trains() -> None:
    reference = library_model(BERT)
    model, _ = imported(BERT, reference)
    model.train()
    attention = next(n for n, _ in model.named_children() if "attention" in n)
    before = getattr(model, attention).state_dict()["self.query.weight"].clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randint(0, 100, (4, 12))
    out = model(x)
    loss = (out[0] if isinstance(out, tuple) else out).pow(2).mean()
    loss.backward()
    optimizer.step()
    assert not torch.equal(getattr(model, attention).state_dict()["self.query.weight"], before)


def test_library_nodes_refuse_classes_outside_the_allowlist() -> None:
    from backend.core.engines.model_studio.library_nodes import component_id

    package = {
        "mgir_version": "0.1.0",
        "kind": "model_package",
        "name": "bad",
        "symbols": {"B": {"kind": "batch", "min": 1, "example": 2}},
        "definitions": {
            "Model": {
                "inputs": [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 4]}}],
                "outputs": [{"name": "y"}],
                "nodes": [
                    {"id": "n", "op": component_id(1), "params": {"class_path": "os.system", "out_shape": [-1, 4]}}
                ],
                "edges": [{"src": "$in:x", "dst": "n:x"}, {"src": "n:out", "dst": "$out:y"}],
            }
        },
        "submodels": {"model": {"definition": "Model"}},
    }
    a = analyze(ModelPackage.model_validate(package))
    assert any("not a class of an allowed library" in d.message for d in a.errors)
    package["definitions"]["Model"]["nodes"][0]["params"] = {
        "class_path": "torch.nn.Linear",
        "init": {"args": [{"$config": "evil.Config", "values": {}}], "kwargs": {}},
        "out_shape": [-1, 4],
    }
    assert any("not in an allowed library" in d.message for d in analyze(ModelPackage.model_validate(package)).errors)


def test_a_torch_module_without_a_component_becomes_a_library_node() -> None:
    from backend.core.engines.model_import.builders import BuiltModel
    from backend.core.engines.model_import.graph import Dims
    from backend.core.engines.model_import.library import recording_constructors

    with torch.device("meta"), recording_constructors():
        module = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.PReLU(6))
    inputs = {"input": torch.empty(2, 4, device="meta")}
    built = BuiltModel(module.eval(), inputs, Dims(batch=2), "Sequential", "", None, "torch", "m")
    graph = trace_graph(built)
    ops = [n["op"] for n in graph.package["definitions"]["Model"]["nodes"]]
    assert ops.count("core.library.Module@1") == 1 and graph.opaque_nodes == 0  # PReLU owns weights: a library node
    prelu = next(n for n in graph.package["definitions"]["Model"]["nodes"] if n["op"] == "core.library.Module@1")
    assert prelu["params"]["class_path"] == "torch.nn.modules.activation.PReLU"
    assert prelu["params"]["init"] == {"args": [6], "kwargs": {}}


def test_a_deployed_graph_with_library_nodes_installs_the_library() -> None:
    from backend.core.engines.ml.serving.deploy import library_packages

    source = 'self.n = mgir_library("transformers.models.bert.modeling_bert.BertAttention", {})'
    assert library_packages(source) == f" transformers=={transformers.__version__.split('+')[0]}"
    assert library_packages("self.n = nn.Linear(2, 2)") == ""
