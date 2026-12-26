"""Which nodes will train is said before a run: in the import analysis and in the validation report (D3)."""

from __future__ import annotations

import torch
from torch import nn

from backend.core.engines.model_import.analyse import analyse
from backend.core.engines.model_import.builders import BuiltModel
from backend.core.engines.model_import.graph import Dims
from backend.core.engines.model_import.library import recording_constructors
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.validator import analyze, report


class LocalGate(nn.Module):
    """Owns a weight and comes from no allowed library: it can only be an external node."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = nn.Parameter(torch.ones(6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate


def test_every_imported_node_says_whether_it_trains() -> None:
    with torch.device("meta"), recording_constructors():
        module = nn.Sequential(nn.Linear(4, 6), nn.PReLU(6), LocalGate())
    inputs = {"input": torch.empty(2, 4, device="meta")}
    result = analyse(BuiltModel(module.eval(), inputs, Dims(batch=2), "Sequential", "", None, "torch", "m"))

    assert [n["backing"] for n in result["nodes"]] == ["component", "library", "not_trainable"]
    linear, prelu, gate = result["nodes"]
    assert linear["note"] == "" and "torch.nn.modules.activation.PReLU" in prelu["note"]
    assert "allowed" in gate["note"] and "Replace it with components" in gate["note"]
    assert len(result["nodes"]) == result["graph_nodes"]

    checked = report(analyze(ModelPackage.model_validate(result["package"])))
    assert {n["id"]: n["backing"] for n in result["nodes"]} == {k: v["backing"] for k, v in checked["nodes"].items()}
    warnings = [d for d in checked["diagnostics"] if d["code"] == "W-TRAIN-101"]
    assert [d["node"] for d in warnings] == [gate["id"]] and warnings[0]["severity"] == "warning"
    assert checked["valid"]  # it can still be edited
