"""Flow and point-cloud packs: parameter count and output shapes agree with PyTorch; flows are invertible."""

from __future__ import annotations

import types
from typing import Any

import pytest
import torch

from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.components import catalog
from backend.core.engines.model_studio.dryrun import dry_run
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.validator import analyze, report


def _package(op: str, params: dict[str, Any], inputs: dict[str, list[Any]], outputs: list[str]) -> ModelPackage:
    """One node fed by float32 graph inputs; each named output port goes to a graph output of the same name."""
    return ModelPackage.model_validate(
        {
            "name": "flow_probe",
            "symbols": {"B": {"example": 3}},
            "submodels": {"model": {"definition": "Model"}},
            "definitions": {
                "Model": {
                    "inputs": [{"name": n, "type": {"dtype": "float32", "shape": s}} for n, s in inputs.items()],
                    "outputs": [{"name": o} for o in outputs],
                    "nodes": [{"id": "layer", "uid": "layer", "op": op, "params": params}],
                    "edges": [
                        *({"src": f"$in:{n}", "dst": f"layer:{n}"} for n in inputs),
                        *({"src": f"layer:{o}", "dst": f"$out:{o}"} for o in outputs),
                    ],
                }
            },
        }
    )


def _build(package: ModelPackage) -> torch.nn.Module:
    module = types.ModuleType("flow_generated")
    exec(compile(generate(analyze(package))["files"]["model.py"], "<generated>", "exec"), module.__dict__)
    return module.build_model()


CASES = [
    ("pack.flow.ActNorm@1", {"features": 6}, {"x": ["B", 6]}, ["out", "logdet"], [[3, 6], [3]]),
    ("pack.flow.ActNorm@1", {"features": 6}, {"x": ["B", 5, 6]}, ["out", "logdet"], [[3, 5, 6], [3]]),
    ("pack.flow.AffineCoupling@1", {"features": 7, "hidden": 10}, {"x": ["B", 7]}, ["out", "logdet"], [[3, 7], [3]]),
    ("pack.flow.Invertible1x1@1", {"features": 5}, {"x": ["B", 5]}, ["out", "logdet"], [[3, 5], [3]]),
    ("pack.pointcloud.SharedMLP@1", {"in_features": 3, "out_features": 8}, {"x": ["B", 20, 3]}, ["out"], [[3, 20, 8]]),
    (
        "pack.pointcloud.SharedMLP@1",
        {"in_features": 3, "out_features": 8, "batch_norm": False},
        {"x": ["B", 20, 3]},
        ["out"],
        [[3, 20, 8]],
    ),
    ("pack.pointcloud.MaxPoolPoints@1", {}, {"x": ["B", 20, 8]}, ["out"], [[3, 8]]),
    ("pack.pointcloud.FarthestPointSample@1", {"num_points": 6}, {"xyz": ["B", 20, 3]}, ["out"], [[3, 6, 3]]),
    (
        "pack.pointcloud.KNNGroup@1",
        {"k": 4},
        {"xyz": ["B", 20, 3], "features": ["B", 20, 5]},
        ["out"],
        [[3, 20, 4, 8]],
    ),
]


@pytest.mark.parametrize(
    ("op", "params", "inputs", "outputs", "shapes"), CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)]
)
def test_component_matches_pytorch(
    op: str, params: dict[str, Any], inputs: dict[str, list[Any]], outputs: list[str], shapes: list[list[int]]
) -> None:
    package = _package(op, params, inputs, outputs)
    analysis = analyze(package)
    result = report(analysis)
    assert result["valid"], result["diagnostics"]
    assert [result["outputs"][o]["example"] for o in outputs] == shapes
    model = _build(package).eval()
    assert result["summary"]["parameters"] == sum(p.numel() for p in model.parameters())
    dry = dry_run(analysis)
    assert dry["ok"], dry
    assert [dry["outputs"][o] for o in outputs] == shapes
    real = [torch.rand([3 if d == "B" else d for d in dims]) for dims in inputs.values()]
    with torch.no_grad():
        out = model(*real)
    out = out if isinstance(out, tuple) else (out,)
    assert [list(t.shape) for t in out] == shapes
    assert all(torch.isfinite(t).all() for t in out)


def test_flow_layers_are_invertible_and_logdet_matches_the_jacobian() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 6, dtype=torch.float64)
    for op, params in (
        ("pack.flow.ActNorm@1", {"features": 6}),
        ("pack.flow.AffineCoupling@1", {"features": 6, "hidden": 8}),
        ("pack.flow.Invertible1x1@1", {"features": 6}),
    ):
        layer = _build(_package(op, params, {"x": ["B", 6]}, ["out", "logdet"])).layer.double()
        with torch.no_grad():
            for p in layer.parameters():  # random, non-identity weights
                p.add_(0.3 * torch.randn_like(p))
        y, logdet = layer(x)
        jacobian = torch.autograd.functional.jacobian(lambda v, layer=layer: layer(v)[0], x).reshape(6, 6)
        assert logdet.item() == pytest.approx(torch.linalg.slogdet(jacobian)[1].item(), abs=1e-8), op
    # Inverse of the coupling: b = (y_b - t) * exp(-s) recovers the input.
    coupling = _build(
        _package("pack.flow.AffineCoupling@1", {"features": 6, "hidden": 8}, {"x": ["B", 6]}, ["out", "logdet"])
    ).layer.double()
    y, _ = coupling(x)
    s, t = coupling.net(y[:, :3]).chunk(2, dim=-1)
    recovered = torch.cat([y[:, :3], (y[:, 3:] - t) * torch.exp(-torch.tanh(s))], dim=-1)
    torch.testing.assert_close(recovered, x)


def test_max_pool_is_permutation_invariant_and_fps_spreads_points() -> None:
    pool = _build(_package("pack.pointcloud.MaxPoolPoints@1", {}, {"x": ["B", 9, 4]}, ["out"]))
    x = torch.randn(2, 9, 4)
    torch.testing.assert_close(pool(x), pool(x[:, torch.randperm(9)]))
    torch.testing.assert_close(pool(x), x.max(dim=1).values)
    fps = _build(_package("pack.pointcloud.FarthestPointSample@1", {"num_points": 2}, {"xyz": ["B", 4, 3]}, ["out"]))
    corners = torch.tensor([[[0.0, 0, 0], [0.1, 0, 0], [10.0, 0, 0], [0.0, 0.1, 0]]])
    assert fps(corners)[0, 1].tolist() == [10.0, 0.0, 0.0]


def test_knn_group_returns_nearest_neighbours_with_relative_offsets() -> None:
    knn = _build(
        _package("pack.pointcloud.KNNGroup@1", {"k": 2}, {"xyz": ["B", 3, 3], "features": ["B", 3, 1]}, ["out"])
    )
    xyz = torch.tensor([[[0.0, 0, 0], [1.0, 0, 0], [5.0, 0, 0]]])
    out = knn(xyz, torch.tensor([[[10.0], [11.0], [12.0]]]))
    assert out[0, 0].tolist() == [[10.0, 0.0, 0.0, 0.0], [11.0, 1.0, 0.0, 0.0]]
    assert out[0, 2, 0].tolist() == [12.0, 0.0, 0.0, 0.0]


def test_shape_errors_name_the_node() -> None:
    cases = [
        _package("pack.flow.AffineCoupling@1", {"features": 4}, {"x": ["B", 5]}, ["out"]),
        _package("pack.flow.ActNorm@1", {"features": 4}, {"x": ["B", 5]}, ["out"]),
        _package("pack.pointcloud.FarthestPointSample@1", {"num_points": 30}, {"xyz": ["B", 20, 3]}, ["out"]),
        _package("pack.pointcloud.FarthestPointSample@1", {"num_points": 5}, {"xyz": ["B", 20, 2]}, ["out"]),
        _package("pack.pointcloud.KNNGroup@1", {"k": 4}, {"xyz": ["B", 20, 3], "features": ["B", 19, 2]}, ["out"]),
        _package("pack.pointcloud.MaxPoolPoints@1", {}, {"x": ["B", 8]}, ["out"]),
    ]
    for package in cases:
        errors = [d for d in report(analyze(package))["diagnostics"] if d["code"].startswith("E-SHAPE")]
        assert errors and errors[0]["node"] == "layer", package


def test_categories_are_served_with_the_catalog() -> None:
    assert {"flow", "pointcloud"} <= {c["id"] for c in catalog()["categories"]}
