"""Registered custom components used in graphs (ISS-0123): validation, codegen, dry-run, training and the policy."""

from __future__ import annotations

import copy
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.components import scoped_components
from backend.core.engines.model_studio.custom_components import CustomCodeDisabledError, CustomComponentStore
from backend.core.engines.model_studio.custom_lowering import check_graph_execution, custom_ops, lower
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.trainer import GraphTrainingParams, load_trained, train_graph
from backend.core.engines.model_studio.validator import analyze, report
from backend.core.features.stages import training as training_stage
from backend.core.platform.config import settings
from backend.core.tenancy.identity import auth

from .studio_app import studio_app

RESIDUAL: dict[str, Any] = {
    "name": "LinearResidual",
    "category": "mlp",
    "ports": [
        {"direction": "in", "name": "x", "shape": "[B, F]"},
        {"direction": "out", "name": "y", "shape": "[B, F]"},
    ],
    "params": [{"name": "features", "type": "int", "default": 64}, {"name": "scale", "type": "float", "default": 0.5}],
    "init_source": "self.lin = nn.Linear(features, features)\nself.scale = scale",
    "forward_source": "def forward(self, x):\n    return x + self.scale * F.relu(self.lin(x))",
    "shape_rule": "out = x",
}
REF = "custom.LinearResidual@1"


def _registered(fields: dict[str, Any], parameters: int = 64 * 64 + 64) -> dict[str, Any]:
    """A record as the store keeps it after a passing test and registration (no test process needed)."""
    return {
        **copy.deepcopy(fields),
        "id": "cc_000000000001",
        "project_id": "default",
        "status": "registered",
        "version": 1,
        "ref": f"custom.{fields['name']}@1",
        "source_hash": "sha256:x",
        "last_test": {"ok": True, "matches_rule": True, "parameters": parameters},
    }


def _graph(op: str = REF, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """The MLP regressor template with a custom node between the last hidden layer and the head."""
    found = get_template("mlp_regressor")
    assert found is not None
    package = copy.deepcopy(found["package"])
    model = package["definitions"]["Model"]
    model["nodes"].append(
        {"id": "res", "uid": "res", "op": op, "params": {"features": 64} if params is None else params}
    )
    model["edges"] = [e for e in model["edges"] if e["src"] != "act2:out"] + [
        {"src": "act2:out", "dst": "res:x"},
        {"src": "res:y", "dst": "head:x"},
    ]
    return package


def test_a_registered_component_validates_and_generates_code() -> None:
    package = ModelPackage.model_validate(_graph())
    assert custom_ops(package) == {REF}
    unknown = report(analyze(package))
    assert not unknown["valid"] and any(d["code"] == "E-STRUCT-007" for d in unknown["diagnostics"])

    with scoped_components([lower(_registered(RESIDUAL))]):
        analysis = analyze(package)
        result = report(analysis)
        assert result["valid"], result["diagnostics"]
        code = generate(analysis)
    assert analysis.param_counts["res"] == 64 * 64 + 64
    source = code["files"]["model.py"]
    assert "class LinearResidual(nn.Module):" in source
    assert "self.res = LinearResidual(features=64, scale=0.5)" in source
    module = types.ModuleType("generated")
    exec(compile(source, "<model.py>", "exec"), module.__dict__)
    assert module.build_model()(torch.zeros(3, 16)).shape == (3, 1)
    assert analyze(package).errors  # out of scope again


def test_shape_rules_are_symbolic_and_comparisons_use_example_values() -> None:
    half = _registered(
        {
            **RESIDUAL,
            "name": "Half",
            "params": [],
            "init_source": "",
            "forward_source": "def forward(self, x):\n    return x[:, : x.shape[1] // 2]",
            "shape_rule": "y = [B, F // 2]",
        },
        parameters=0,
    )
    package = _graph("custom.Half@1", {})
    package["definitions"]["Model"]["nodes"][-2]["params"]["in_features"] = 32  # head after Half: 64 // 2
    with scoped_components([lower(half)]):
        assert report(analyze(ModelPackage.model_validate(package)))["valid"]
        package["definitions"]["Model"]["nodes"][-2]["params"]["in_features"] = 64
        broken = report(analyze(ModelPackage.model_validate(package)))
    assert not broken["valid"]

    widest = lower(_registered({**half, "name": "Widest", "shape_rule": "y = [B, max(F, 100)]"}, parameters=0))
    with scoped_components([widest]):
        analysis = analyze(ModelPackage.model_validate(_graph("custom.Widest@1", {})))
    assert any(d.node == "head" for d in analysis.errors)  # [B, 100] does not fit the head's 64 inputs

    # max over the batch symbol cannot be decided symbolically: the rule is evaluated at B's example value
    batch = lower(_registered({**half, "name": "AtLeastFour", "shape_rule": "y = [max(B, 4), F]"}, parameters=0))
    with scoped_components([batch]):
        analysis = analyze(ModelPackage.model_validate(_graph("custom.AtLeastFour@1", {})))
    example = analysis.env.concrete(analysis.env.symbol("B"))
    assert example is not None
    assert list(analysis.types[("res", "y")].shape) == [max(example, 4), 64]


def test_training_a_graph_with_a_custom_component(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 16)).astype(np.float32)
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(16)])
    frame["target"] = x[:, 0] * 2.0
    frame.to_csv(tmp_path / "data.csv", index=False)
    params = GraphTrainingParams(
        package=_graph(), dataset_path=str(tmp_path / "data.csv"), output_dir=str(tmp_path / "out"), num_epochs=2
    )
    with scoped_components([lower(_registered(RESIDUAL))]):
        result = train_graph(params)
    assert result["parameters"]["total"] > 64 * 64
    assert "class LinearResidual" in (tmp_path / "out" / "model.py").read_text()
    model, _ = load_trained(tmp_path / "out")  # model.py is self-contained
    assert model(torch.zeros(2, 16)).shape == (2, 1)


def test_the_execution_policy_decides_where_graph_code_runs() -> None:
    check_graph_execution("auto", "process", auth_on=False, in_process=True)
    check_graph_execution("auto", "container", auth_on=True, in_process=False)  # dry-run in the container tier
    for mode, isolation, auth_on, in_process in [
        ("off", "process", False, False),
        ("on", "process", True, False),
        ("auto", "container", True, True),  # training does not run in a container
        ("auto", "container", False, True),
    ]:
        with pytest.raises(CustomCodeDisabledError):
            check_graph_execution(mode, isolation, auth_on, in_process)


def test_the_training_stage_refuses_custom_code_the_policy_does_not_allow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "MODEL_STORAGE_PATH", tmp_path)
    store = CustomComponentStore(tmp_path / "components")
    record = store.create(RESIDUAL, "default")
    store.record_test(
        record["id"], "default", {**_registered(RESIDUAL)["last_test"], "source_hash": record["source_hash"]}
    )
    store.register(record["id"], "default")
    monkeypatch.setattr(auth, "auth_enabled", lambda: False)
    monkeypatch.setattr(settings, "CUSTOM_CODE_ISOLATION", "process")
    monkeypatch.setattr(settings, "CUSTOM_CODE_EXECUTION", "auto")
    assert [c.ref for c in training_stage._custom_library(_graph(), "default")] == [REF]
    assert training_stage._custom_library(_graph("core.act.ReLU@1", {}), "default") == []  # no custom code
    monkeypatch.setattr(settings, "CUSTOM_CODE_EXECUTION", "off")
    with pytest.raises(CustomCodeDisabledError, match="off"):
        training_stage._custom_library(_graph(), "default")
    monkeypatch.setattr(settings, "CUSTOM_CODE_EXECUTION", "auto")
    monkeypatch.setattr(auth, "auth_enabled", lambda: True)
    with pytest.raises(CustomCodeDisabledError):
        training_stage._custom_library(_graph(), "default")


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(settings, "CUSTOM_CODE_EXECUTION", "auto")
    monkeypatch.setattr(settings, "CUSTOM_CODE_ISOLATION", "process")
    monkeypatch.setattr(auth, "auth_enabled", lambda: False)
    return TestClient(studio_app(tmp_path, monkeypatch))


def test_palette_validate_dry_run_and_codegen_over_the_api(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    url = "/api/v1/model-studio"
    cid = client.post(f"{url}/custom-components", json=RESIDUAL).json()["id"]
    tested = client.post(f"{url}/custom-components/{cid}/test", json={"params": {"features": 8}})
    assert tested.json()["ok"], tested.text
    assert client.post(f"{url}/custom-components/{cid}/register").json()["ref"] == REF

    catalog = client.get(f"{url}/components").json()
    entry = next(c for c in catalog["components"] if c["id"] == REF)
    assert entry["usable_in_graphs"] and entry["source"] == "custom" and entry["category"] == "mlp"
    assert entry["params_schema"]["properties"]["features"]["default"] == 64
    assert catalog["custom_components"][0]["usable_in_graphs"]
    assert all(
        c["id"] != REF for c in client.get(f"{url}/components", headers={"X-Project-Id": "p2"}).json()["components"]
    )

    checked = client.post(f"{url}/validate", json={"package": _graph(), "dry_run": True}).json()
    assert checked["valid"], checked["diagnostics"]
    assert checked["dry_run"]["ok"] and checked["dry_run"]["device"] == "cpu (process)"
    assert checked["dry_run"]["outputs"] == {"y": [checked["dry_run"]["outputs"]["y"][0], 1]}
    code = client.post(f"{url}/codegen", json={"package": _graph()})
    assert code.status_code == 200 and "class LinearResidual" in code.json()["files"]["model.py"]
    other = client.post(f"{url}/codegen", json={"package": _graph()}, headers={"X-Project-Id": "p2"})
    assert other.status_code == 422  # another project's component is unknown there

    monkeypatch.setattr(settings, "CUSTOM_CODE_EXECUTION", "off")
    refused = client.post(f"{url}/validate", json={"package": _graph(), "dry_run": True}).json()
    assert refused["valid"] and refused["dry_run"]["refused"]
    assert any(d["code"] == "W-DRYRUN-102" for d in refused["diagnostics"])
