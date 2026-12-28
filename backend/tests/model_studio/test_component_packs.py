"""Component packs (d09 §9): each pack component's parameter count and output shape agree with PyTorch."""

from __future__ import annotations

import types
from typing import Any

import pytest
import torch

from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.components import COMPONENTS, catalog
from backend.core.engines.model_studio.dryrun import dry_run
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.validator import analyze, report


def _package(op: str, params: dict[str, Any], inputs: dict[str, tuple[str, list[Any]]]) -> ModelPackage:
    """One node fed by graph inputs of the given types, its output as the graph output."""
    return ModelPackage.model_validate(
        {
            "name": "pack_probe",
            "symbols": {"B": {"example": 3}},
            "submodels": {"model": {"definition": "Model"}},
            "definitions": {
                "Model": {
                    "inputs": [{"name": n, "type": {"dtype": d, "shape": s}} for n, (d, s) in inputs.items()],
                    "outputs": [{"name": "y"}],
                    "nodes": [{"id": "layer", "uid": "layer", "op": op, "params": params}],
                    "edges": [
                        *({"src": f"$in:{n}", "dst": f"layer:{n}"} for n in inputs),
                        {"src": "layer:out", "dst": "$out:y"},
                    ],
                }
            },
        }
    )


def _build(package: ModelPackage) -> torch.nn.Module:
    module = types.ModuleType("pack_generated")
    exec(compile(generate(analyze(package))["files"]["model.py"], "<generated>", "exec"), module.__dict__)
    return module.build_model()


CASES = [
    ("pack.ssm.DiagonalSSM@1", {"d_model": 8, "d_state": 4}, {"x": ("float32", ["B", 12, 8])}, [3, 12, 8]),
    (
        "pack.temporal.TCNBlock@1",
        {"in_channels": 2, "out_channels": 6, "kernel_size": 3, "dilation": 2},
        {"x": ("float32", ["B", 2, 10])},
        [3, 6, 10],
    ),
    ("pack.temporal.TCNBlock@1", {"in_channels": 4, "out_channels": 4}, {"x": ("float32", ["B", 4, 5])}, [3, 4, 5]),
    ("pack.diffusion.TimestepEmbedding@1", {"dim": 9, "hidden": 16}, {"t": ("int64", ["B"])}, [3, 16]),
    ("pack.vae.Reparameterize@1", {}, {"mu": ("float32", ["B", 5]), "logvar": ("float32", ["B", 5])}, [3, 5]),
    ("pack.vae.GaussianKL@1", {}, {"mu": ("float32", ["B", 5]), "logvar": ("float32", ["B", 5])}, []),
    (
        "pack.gnn.GraphConv@1",
        {"in_features": 6, "out_features": 4},
        {"x": ("float32", ["B", 7, 6]), "adj": ("float32", ["B", 7, 7])},
        [3, 7, 4],
    ),
    (
        "pack.gnn.GraphAttention@1",
        {"in_features": 6, "head_features": 3, "heads": 2},
        {"x": ("float32", ["B", 7, 6]), "adj": ("float32", ["B", 7, 7])},
        [3, 7, 6],
    ),
    (
        "pack.gnn.GraphIsomorphism@1",
        {"in_features": 6, "out_features": 5},
        {"x": ("float32", ["B", 7, 6]), "adj": ("float32", ["B", 7, 7])},
        [3, 7, 5],
    ),
    (
        "pack.gnn.GraphTransformerLayer@1",
        {"dim": 6, "heads": 2, "hidden": 9, "max_hops": 3},
        {"x": ("float32", ["B", 7, 6]), "adj": ("float32", ["B", 7, 7]), "mask": ("float32", ["B", 7])},
        [3, 7, 6],
    ),
    (
        "pack.gnn.GraphReadout@1",
        {"mode": "sum"},
        {"x": ("float32", ["B", 7, 6]), "mask": ("float32", ["B", 7])},
        [3, 6],
    ),
    (
        "pack.metric.Accuracy@1",
        {},
        {"pred": ("float32", ["B", 4]), "target": ("int64", ["B"])},
        [],
    ),
    (
        "pack.vision.PatchEmbedding@1",
        {"in_channels": 3, "embed_dim": 12, "patch_size": 4},
        {"x": ("float32", ["B", 3, 16, 12])},
        [3, 12, 12],
    ),
    (
        "pack.vision.ClassTokenPosition@1",
        {"dim": 8, "tokens": 7},
        {"x": ("float32", ["B", 6, 8])},
        [3, 7, 8],
    ),
    (
        "pack.metric.MeanAbsoluteError@1",
        {},
        {"pred": ("float32", ["B", 2]), "target": ("float32", ["B", 2])},
        [],
    ),
]


@pytest.mark.parametrize(("op", "params", "inputs", "shape"), CASES, ids=[c[0] for c in CASES])
def test_pack_component_matches_pytorch(op: str, params: dict[str, Any], inputs: Any, shape: list[int]) -> None:
    package = _package(op, params, inputs)
    analysis = analyze(package)
    result = report(analysis)
    assert result["valid"], result["diagnostics"]
    assert result["outputs"]["y"]["example"] == shape
    model = _build(package).eval()
    assert result["summary"]["parameters"] == sum(p.numel() for p in model.parameters())
    dry = dry_run(analysis)
    assert dry["ok"], dry
    assert dry["outputs"]["y"] == shape
    # Real values on CPU, too: finite outputs of the expected shape.
    real = []
    for dtype, dims in inputs.values():
        concrete = [3 if d == "B" else d for d in dims]
        real.append(torch.randint(0, 4, concrete) if dtype == "int64" else torch.rand(concrete))
    with torch.no_grad():
        out = model(*real)
    assert list(out.shape) == shape
    assert torch.isfinite(out).all()


def test_helpers_are_emitted_once_and_only_when_used() -> None:
    package = _package(
        "pack.gnn.GraphConv@1",
        {"in_features": 6, "out_features": 4, "bias": False},
        {"x": ("float32", ["B", 7, 6]), "adj": ("float32", ["B", 7, 7])},
    )
    source = generate(analyze(package))["files"]["model.py"]
    assert source.count("class MgirGraphConv(nn.Module):") == 1
    assert "MgirDiagonalSSM" not in source
    assert "self.layer = MgirGraphConv(6, 4, bias=False)" in source
    plain = _package("core.nn.Linear@1", {"in_features": 2, "out_features": 1}, {"x": ("float32", ["B", 2])})
    assert "Mgir" not in generate(analyze(plain))["files"]["model.py"]


def test_shape_errors_name_the_port() -> None:
    bad_adj = _package(
        "pack.gnn.GraphConv@1",
        {"in_features": 6, "out_features": 4},
        {"x": ("float32", ["B", 7, 6]), "adj": ("float32", ["B", 5, 5])},
    )
    diagnostics = report(analyze(bad_adj))["diagnostics"]
    assert any(d["code"] == "E-SHAPE-002" and d["node"] == "layer" for d in diagnostics), diagnostics
    bad_target = _package("pack.metric.Accuracy@1", {}, {"pred": ("float32", ["B", 4]), "target": ("float32", ["B"])})
    assert any(d["code"] == "E-DTYPE-001" for d in report(analyze(bad_target))["diagnostics"])
    bad_tokens = _package("pack.vision.ClassTokenPosition@1", {"dim": 8, "tokens": 6}, {"x": ("float32", ["B", 6, 8])})
    assert any(d["code"] == "E-SHAPE-002" for d in report(analyze(bad_tokens))["diagnostics"])


def test_pack_categories_are_served_with_the_catalog() -> None:
    served = catalog()
    ids = {c["id"] for c in served["categories"]}
    assert {"ssm", "generative", "graph", "metric", "vision"} <= ids
    assert all(c.category in ids for c in COMPONENTS.values())


def test_tcn_block_matches_a_reference_pytorch_block_and_is_causal() -> None:
    package = _package(
        "pack.temporal.TCNBlock@1",
        {"in_channels": 2, "out_channels": 3, "kernel_size": 2, "dilation": 4},
        {"x": ("float32", ["B", 2, 16])},
    )
    model = _build(package).eval()
    block = model.layer
    reference = torch.nn.ModuleDict(
        {
            "conv1": torch.nn.Conv1d(2, 3, 2, dilation=4),
            "conv2": torch.nn.Conv1d(3, 3, 2, dilation=4),
            "residual": torch.nn.Conv1d(2, 3, 1),
        }
    )
    assert report(analyze(package))["summary"]["parameters"] == sum(p.numel() for p in reference.parameters())
    reference.load_state_dict({k: v for k, v in block.state_dict().items()})
    x = torch.randn(3, 2, 16)
    pad = torch.nn.functional.pad
    with torch.no_grad():
        y = torch.relu(reference["conv1"](pad(x, (4, 0))))
        y = torch.relu(reference["conv2"](pad(y, (4, 0))))
        expected = torch.relu(y + reference["residual"](x))
        torch.testing.assert_close(model(x), expected)
        changed = x.clone()
        changed[..., 10:] += 5.0  # the future changes; outputs up to step 9 must not
        torch.testing.assert_close(model(changed)[..., :10], model(x)[..., :10])


def test_tcn_block_rejects_a_channel_mismatch() -> None:
    bad = _package("pack.temporal.TCNBlock@1", {"in_channels": 3, "out_channels": 4}, {"x": ("float32", ["B", 2, 8])})
    assert any(d["node"] == "layer" for d in report(analyze(bad))["diagnostics"])
