"""The ``modelwright-3d`` plugin: its data type and components, and what the platform says without it."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from first_party_plugins import registered, without_plugin_entries
from model_studio.test_component_packs_flow import _build, _package
from model_studio.test_component_packs_flow import test_component_matches_pytorch as check_component

from backend.core.engines.ml.modalities import get_modality
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from backend.core.engines.model_studio.components import catalog
from backend.core.engines.model_studio.validator import analyze, report
from backend.core.pipeline.engine.stage_catalog import stage_catalog

HINT = "install or enable the Point clouds plugin on the Plugins screen"
CASES = [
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


@pytest.fixture
def plugin() -> Iterator[None]:
    with registered("modelwright-3d"):
        yield


@pytest.mark.parametrize(
    ("op", "params", "inputs", "outputs", "shapes"), CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)]
)
def test_a_component_matches_pytorch(
    plugin: None, op: str, params: dict[str, Any], inputs: Any, outputs: list[str], shapes: list[list[int]]
) -> None:
    check_component(op, params, inputs, outputs, shapes)


def test_max_pool_is_permutation_invariant_and_fps_spreads_points(plugin: None) -> None:
    pool = _build(_package("pack.pointcloud.MaxPoolPoints@1", {}, {"x": ["B", 9, 4]}, ["out"]))
    x = torch.randn(2, 9, 4)
    torch.testing.assert_close(pool(x), pool(x[:, torch.randperm(9)]))
    torch.testing.assert_close(pool(x), x.max(dim=1).values)
    fps = _build(_package("pack.pointcloud.FarthestPointSample@1", {"num_points": 2}, {"xyz": ["B", 4, 3]}, ["out"]))
    corners = torch.tensor([[[0.0, 0, 0], [0.1, 0, 0], [10.0, 0, 0], [0.0, 0.1, 0]]])
    assert fps(corners)[0, 1].tolist() == [10.0, 0.0, 0.0]


def test_knn_group_returns_nearest_neighbours_with_relative_offsets(plugin: None) -> None:
    knn = _build(
        _package("pack.pointcloud.KNNGroup@1", {"k": 2}, {"xyz": ["B", 3, 3], "features": ["B", 3, 1]}, ["out"])
    )
    xyz = torch.tensor([[[0.0, 0, 0], [1.0, 0, 0], [5.0, 0, 0]]])
    out = knn(xyz, torch.tensor([[[10.0], [11.0], [12.0]]]))
    assert out[0, 0].tolist() == [[10.0, 0.0, 0.0, 0.0], [11.0, 1.0, 0.0, 0.0]]
    assert out[0, 2, 0].tolist() == [12.0, 0.0, 0.0, 0.0]


def test_shape_errors_name_the_node(plugin: None) -> None:
    cases = [
        _package("pack.pointcloud.FarthestPointSample@1", {"num_points": 30}, {"xyz": ["B", 20, 3]}, ["out"]),
        _package("pack.pointcloud.FarthestPointSample@1", {"num_points": 5}, {"xyz": ["B", 20, 2]}, ["out"]),
        _package("pack.pointcloud.KNNGroup@1", {"k": 4}, {"xyz": ["B", 20, 3], "features": ["B", 19, 2]}, ["out"]),
        _package("pack.pointcloud.MaxPoolPoints@1", {}, {"x": ["B", 8]}, ["out"]),
    ]
    for package in cases:
        errors = [d for d in report(analyze(package))["diagnostics"] if d["code"].startswith("E-SHAPE")]
        assert errors and errors[0]["node"] == "layer", package


def test_the_palette_has_the_plugins_category(plugin: None) -> None:
    [category] = [c for c in catalog()["categories"] if c["id"] == "pointcloud"]
    assert category["label"] == "Point clouds"


def test_clouds_become_a_table_of_descriptors(plugin: None, tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    clouds = tmp_path / "clouds"
    for label, scale in (("flat", (1.0, 1.0, 0.01)), ("tall", (0.1, 0.1, 1.0))):
        (clouds / label).mkdir(parents=True)
        for n in range(2):
            np.save(clouds / label / f"{n}.npy", rng.normal(size=(200, 3)) * scale)
    (clouds / "flat" / "t.xyz").write_text("x y z\n" + "\n".join(f"{a} {b} 0.0" for a, b in rng.normal(size=(30, 2))))
    cloud = get_modality("point_cloud").require("featurize")
    cfg = FeaturizeConfig(modality="point_cloud", n_points=64, seed=3)
    first = cloud(str(clouds), tmp_path / "c_out", cfg)
    again = cloud(str(clouds), tmp_path / "c_out2", cfg)
    a, b = pd.read_csv(first["output_path"]), pd.read_csv(again["output_path"])
    assert a.equals(b)  # the seed fixes the sampling
    flat, tall = a[a["label"] == "flat"], a[a["label"] == "tall"]
    assert flat["planarity"].mean() > tall["planarity"].mean() or flat["linearity"].mean() < tall["linearity"].mean()
    assert np.load(tmp_path / "c_out" / "clouds" / "flat" / "0.npy").shape == (64, 3)
    with pytest.raises(Exception, match="no point clouds"):
        cloud(str(clouds / "flat"), tmp_path / "x", cfg)


def test_without_the_plugin_the_platform_names_it() -> None:
    package = _package("pack.pointcloud.MaxPoolPoints@1", {}, {"x": ["B", 20, 8]}, ["out"])
    with without_plugin_entries("component"), without_plugin_entries("modality"):
        errors = [d["message"] for d in report(analyze(package))["diagnostics"] if d["code"] == "E-STRUCT-007"]
        assert errors and all(HINT in e for e in errors), errors
        fields = next(s for s in stage_catalog() if s["id"] == "featurize")["fields"]
        options = next(f for f in fields if f["key"] == "modality")["options"]
        [option] = [o for o in options if o["value"] == "point_cloud"]
        assert option["disabled"] and option["note"] == HINT
        with pytest.raises(ValueError, match=HINT):
            get_modality("point_cloud")
