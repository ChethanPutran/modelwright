"""Imported library models: model-family modules become components (D1) and the rest is rebuilt from its library class
(D2), so the imported graph computes exactly what the library model does, its weights bind and it trains."""

from __future__ import annotations

import types
from typing import Any

import pytest
import torch

from backend.core.engines.model_import.analyse import trace_graph
from backend.core.engines.model_import.builders import build_huggingface, build_timm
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
GPT2 = {
    "model_type": "gpt2",
    "architectures": ["GPT2LMHeadModel"],
    "vocab_size": 100,
    "n_embd": 32,
    "n_layer": 2,
    "n_head": 4,
    "n_positions": 64,
    "bos_token_id": 0,
    "eos_token_id": 0,
}
LLAMA = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "vocab_size": 100,
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 64,
    "max_position_embeddings": 64,
    "rope_theta": 5000.0,
}
T5 = {
    "model_type": "t5",
    "architectures": ["T5ForConditionalGeneration"],
    "vocab_size": 100,
    "d_model": 32,
    "num_layers": 2,
    "num_heads": 4,
    "d_ff": 64,
    "d_kv": 8,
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
    return bound_model(graph, reference), graph


def bound_model(graph: Any, reference: Any) -> Any:
    a = analyze(ModelPackage.model_validate(graph.package))
    assert not a.errors, [d.message for d in a.errors]
    module = types.ModuleType("imported")
    exec(compile(generate(a)["files"]["model.py"], "<imported>", "exec"), module.__dict__)
    model = module.build_model().eval()
    state, counts = bind_state(reference.state_dict(), graph.bindings)
    assert counts["missing"] == counts["mismatched"] == 0
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and not [k for k in missing if not k.endswith(("position_ids", "token_type_ids"))]
    return model


def tokens() -> tuple[torch.Tensor, ...]:
    return (torch.randint(0, 100, (2, 12)),)


def images() -> tuple[torch.Tensor, ...]:
    return (torch.rand(2, 3, 32, 32),)


def pairs() -> tuple[torch.Tensor, ...]:
    return (torch.randint(0, 100, (2, 12)), torch.randint(0, 100, (2, 12)))


def assert_same_output(reference: Any, model: Any, inputs: tuple[torch.Tensor, ...]) -> None:
    names = ("input_ids", "decoder_input_ids") if len(inputs) > 1 else (reference.main_input_name,)
    with torch.no_grad():
        expected = reference(**dict(zip(names, inputs, strict=True)))[0]
        got = model(*inputs)
    got = got[0] if isinstance(got, tuple) else got
    assert torch.allclose(got, expected, atol=1e-5), float((got - expected).abs().max())


# library: the parts still shown as one library module (BERT's embeddings add token types; T5's attention has a
# relative position bias that its blocks share).
@pytest.mark.parametrize(
    ("config", "inputs", "library"),
    [
        (BERT, tokens, ["Library: BertEmbeddings"]),
        (VIT, images, []),
        (GPT2, tokens, []),
        (LLAMA, tokens, []),
        (T5, pairs, ["Library: T5Stack", "Library: T5Stack"]),
    ],
    ids=["bert", "vit", "gpt2", "llama", "t5"],
)
def test_imported_graph_equals_the_library_model(config: dict[str, Any], inputs: Any, library: list[str]) -> None:
    reference = library_model(config)
    model, graph = imported(config, reference)
    nodes = graph.package["definitions"]["Model"]["nodes"]
    assert [n["label"] for n in nodes if n["op"].startswith("core.library.")] == library
    assert graph.opaque_nodes == 0
    assert_same_output(reference, model, inputs())


def test_an_imported_timm_vit_equals_the_library_model() -> None:
    timm = pytest.importorskip("timm")
    torch.manual_seed(0)
    reference = timm.create_model("vit_tiny_patch16_224", pretrained=False).eval()
    graph = trace_graph(build_timm("vit_tiny_patch16_224"))
    assert graph.library_nodes == graph.opaque_nodes == 0
    model = bound_model(graph, reference)
    x = torch.rand(1, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(model(x), reference(x), atol=1e-5)


def test_a_tied_head_binds_from_a_checkpoint_that_stores_the_weight_once() -> None:
    reference = library_model(GPT2)
    graph = trace_graph(build_huggingface("acme/gpt2", GPT2))
    head = next(n for n in graph.package["definitions"]["Model"]["nodes"] if n["id"] == "lm_head")
    assert head["shares"] == "transformer_wte"
    state = {k: v for k, v in reference.state_dict().items() if k != "lm_head.weight"}
    _, counts = bind_state(state, graph.bindings)
    assert counts["missing"] == counts["mismatched"] == 0
    # T5's stacks each hold the shared embedding; its checkpoints store it as "shared.weight" only
    reference = library_model(T5)
    graph = trace_graph(build_huggingface("acme/t5", T5))
    state = {k: v for k, v in reference.state_dict().items() if "embed_tokens" not in k and k != "lm_head.weight"}
    _, counts = bind_state(state, graph.bindings)
    assert counts["missing"] == counts["mismatched"] == 0


@pytest.mark.parametrize(
    "config",
    [
        {**GPT2, "scale_attn_by_inverse_layer_idx": True},
        {**LLAMA, "rope_scaling": {"rope_type": "linear", "factor": 2.0}},
    ],
    ids=["gpt2-layer-scaling", "llama-linear-rope"],
)
def test_attention_the_components_do_not_reproduce_stays_a_library_module(config: dict[str, Any]) -> None:
    reference = library_model(config)
    model, graph = imported(config, reference)
    assert graph.library_nodes > 0 and graph.opaque_nodes == 0
    assert "core.attn.MultiheadSelfAttention@1" not in {n["op"] for n in graph.package["definitions"]["Model"]["nodes"]}
    assert_same_output(reference, model, tokens())


def test_an_imported_graph_with_library_nodes_trains() -> None:
    reference = library_model(BERT)
    model, _ = imported(BERT, reference)
    model.train()
    weight = "embeddings.word_embeddings.weight"  # in the library module of BERT's embeddings
    before = model.state_dict()[weight].clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randint(0, 100, (4, 12))
    out = model(x)
    loss = (out[0] if isinstance(out, tuple) else out).pow(2).mean()
    loss.backward()
    optimizer.step()
    assert not torch.equal(model.state_dict()[weight], before)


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
