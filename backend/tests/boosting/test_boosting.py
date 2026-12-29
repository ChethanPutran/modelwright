"""The XGBoost and LightGBM estimators of the boosting plugin, and what is said about them without it."""

from __future__ import annotations

import json
import sys
from importlib import metadata
from pathlib import Path

import pytest
from first_party_plugins import without_plugin_entries
from model_studio.test_estimators import _classification_csv, _node, _package, _regression_csv, _train, check_component
from modelwright_boosting.estimators import DEFINITIONS

from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.serving.deploy import DeploymentError, build_context
from backend.core.engines.model_studio.components import catalog
from backend.core.engines.model_studio.estimators import EstimatorDef
from backend.core.engines.model_studio.validator import analyze

for library in ("xgboost", "lightgbm"):
    pytest.importorskip(library, reason="the boosting plugin's packages are not installed")


@pytest.mark.parametrize("d", DEFINITIONS, ids=lambda d: d.id)
def test_component_matches_the_library(d: EstimatorDef) -> None:
    check_component(d)


@pytest.mark.parametrize("d", DEFINITIONS, ids=lambda d: d.id)
def test_it_trains_evaluates_and_gets_an_image_with_its_library(d: EstimatorDef, tmp_path: Path) -> None:
    classifier = d.role == "classifier"
    data = (_classification_csv if classifier else _regression_csv)(tmp_path / "data.csv")
    out = tmp_path / "model"
    package = _package([_node("m", d.id.removeprefix("estimator."), n_estimators=20)])
    _train(package, data, out, target_column="label" if classifier else "price")
    metrics = evaluate_graph_model(str(out), str(data))["metrics"]
    assert metrics["accuracy" if classifier else "r2"] > 0.8
    dockerfile = (build_context(str(out), tmp_path / "ctx") / "Dockerfile").read_text()
    assert f"{d.module}=={metadata.version(d.module)}" in dockerfile
    assert ("libgomp1" in dockerfile) == (d.module == "lightgbm")  # its wheel needs the system's OpenMP runtime


def test_without_the_plugin_a_graph_names_it() -> None:
    package = _package([_node("m", "boost.XGBClassifier")])
    with without_plugin_entries("component"):
        assert not [c for c in catalog()["components"] if ".boost." in c["name"]]
        [problem] = [e for e in analyze(package).errors if e.code == "E-STRUCT-007"]
    assert "Boosting plugin" in problem.message


def test_a_trained_model_names_the_plugin_when_its_library_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, out = _regression_csv(tmp_path / "data.csv"), tmp_path / "model"
    _train(_package([_node("m", "boost.LGBMRegressor", n_estimators=5)]), data, out, target_column="price")
    real_version = metadata.version
    for name in [m for m in sys.modules if m.split(".")[0] == "lightgbm"]:
        monkeypatch.setitem(sys.modules, name, None)  # importing it now fails, as where it is not installed

    def no_version(name: str) -> str:
        if name == "lightgbm":
            raise metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(metadata, "version", no_version)
    with pytest.raises(graph_runtime.GraphInputError, match=r"needs the package lightgbm.*Boosting plugin"):
        evaluate_graph_model(str(out), str(data))
    with pytest.raises(DeploymentError, match=r"needs the package lightgbm.*Boosting plugin"):
        build_context(str(out), tmp_path / "ctx")
    assert json.loads((out / "spec.json").read_text())["final_estimator"]
