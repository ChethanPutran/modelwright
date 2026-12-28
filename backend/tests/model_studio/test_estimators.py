"""Classical estimator components (``estimator.*``): schema, shapes, validation, code generation, fitting with stop
and cross-validation, evaluation, batch serving and the safe model format. No network, no Docker."""

from __future__ import annotations

import itertools
import json
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model, headline
from backend.core.engines.ml.runtime import estimator_runtime, graph_runtime
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.model_studio import estimators
from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.components import COMPONENTS, catalog, normalize_params
from backend.core.engines.model_studio.dryrun import dry_run
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.trainer import GraphTrainingError, GraphTrainingParams, train_graph
from backend.core.engines.model_studio.validator import analyze

FEATURES = 6


def _package(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, str]] | None = None,
    outputs: list[str] | None = None,
    features: int = FEATURES,
    dtype: str = "float32",
) -> ModelPackage:
    ids = [n["id"] for n in nodes]
    chain = [{"src": "$in:x", "dst": f"{ids[0]}:x"}] + [
        {"src": f"{a}:out", "dst": f"{b}:x"} for a, b in itertools.pairwise(ids)
    ]
    last_port = {"clusterer": "labels", "classifier": "pred", "regressor": "pred"}.get(
        estimators.BY_ID[nodes[-1]["op"].split("@")[0]].role if nodes[-1]["op"].startswith("estimator.") else "", "out"
    )
    edges = edges if edges is not None else [*chain, {"src": f"{ids[-1]}:{last_port}", "dst": "$out:y"}]
    return ModelPackage.model_validate(
        {
            "name": "est_probe",
            "symbols": {"B": {"example": 8}},
            "submodels": {"model": {"definition": "Model"}},
            "definitions": {
                "Model": {
                    "inputs": [{"name": "x", "type": {"dtype": dtype, "shape": ["B", features]}}],
                    "outputs": [{"name": n} for n in (outputs or ["y"])],
                    "nodes": [{"uid": n["id"], **n} for n in nodes],
                    "edges": edges,
                }
            },
        }
    )


def _node(id_: str, op: str, **params: Any) -> dict[str, Any]:
    return {"id": id_, "op": f"estimator.{op}", "params": params}


def _classification_csv(path: Path, rows: int = 240) -> Path:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(rows, FEATURES)).astype(np.float32)
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(FEATURES)])
    frame["label"] = np.where(x[:, 0] + x[:, 1] > 0, "yes", "no")
    frame.to_csv(path, index=False)
    return path


def _regression_csv(path: Path, rows: int = 240) -> Path:
    rng = np.random.default_rng(4)
    x = rng.normal(size=(rows, FEATURES)).astype(np.float32)
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(FEATURES)])
    frame["price"] = x[:, 0] * 3 - x[:, 1] * 2 + rng.normal(scale=0.05, size=rows)
    frame.to_csv(path, index=False)
    return path


def _train(package: ModelPackage, data: Path, out: Path, hooks: RunHooks | None = None, **kw: Any) -> dict[str, Any]:
    return train_graph(
        GraphTrainingParams(package=package.model_dump(mode="json"), dataset_path=str(data), output_dir=str(out), **kw),
        hooks,
    )


# ---- components ---------------------------------------------------------------------------------------------------

AVAILABLE = [d for d in estimators.DEFINITIONS if d.available]


def test_family_is_in_the_catalog_with_schemas_from_the_config_models() -> None:
    cat = catalog()
    category = {"id": "estimator", "label": "Classical ML (scikit-learn)", "icon": "decisionTree", "group": "Classical ML"}
    assert category in cat["categories"]
    manifests = {c["name"]: c for c in cat["components"] if c["category"] == "estimator"}
    assert set(manifests) == {d.id for d in estimators.DEFINITIONS}
    forest = manifests["estimator.ensemble.RandomForestClassifier"]["params_schema"]["properties"]
    assert forest["n_estimators"]["default"] == 100 and forest["n_estimators"]["minimum"] == 1
    assert forest["max_depth"]["x-kind"] == "optional_int" and forest["max_depth"]["default"] is None
    assert manifests["estimator.svm.SVC"]["params_schema"]["properties"]["kernel"]["enum"] == [
        "rbf",
        "linear",
        "poly",
        "sigmoid",
    ]
    assert all(m["available"] == (m["name"] in {d.id for d in AVAILABLE}) for m in manifests.values())


def test_unavailable_optional_estimators_say_why_and_fail_validation() -> None:
    missing = [d for d in estimators.DEFINITIONS if not d.available]
    for d in missing:
        comp = COMPONENTS[f"{d.id}@1"]
        assert comp.available is False and d.pip in comp.disabled_note
        a = analyze(_package([_node("m", d.id.removeprefix("estimator."))]))
        assert "E-EST-004" in {x.code for x in a.errors}
        with pytest.raises(ImportError):
            estimators.instantiate(d, normalize_params(comp, {}))


@pytest.mark.parametrize("d", AVAILABLE, ids=lambda d: d.id)
def test_component_matches_scikit_learn(d: estimators.EstimatorDef) -> None:
    """Defaults build the scikit-learn class; the static output shapes equal what the fitted pipeline returns."""
    comp = COMPONENTS[f"{d.id}@1"]
    params = normalize_params(comp, {})
    assert params == {k: v for k, v in d.config().model_dump().items()}
    est = estimators.instantiate(d, params)
    assert type(est).__name__ == d.cls
    for name, value in est.get_params().items():
        if name in d.config.model_fields and name not in ("class_weight",):
            assert value == params[name], name
    assert comp.count(params) == 0
    ops = d.id.removeprefix("estimator.")
    node = _node("m", ops, **({"n_components": 3} if d.cls == "PCA" else {}))
    a = analyze(_package([node]))
    assert not a.errors, [e.message for e in a.errors]
    result = dry_run(a)
    assert result["ok"], result
    out_name = "y"
    plan = estimators.plan_of(a)
    assert list(plan.outputs) == [out_name]
    x = np.random.default_rng(0).normal(size=(60, FEATURES))
    y = np.arange(60) % 3 if d.role == "classifier" else np.random.default_rng(1).normal(size=60)
    model = estimators.build_pipeline(plan).fit(x, y)
    got = estimators.model_outputs(plan, model, x)[out_name]
    static = [a.env.concrete(dim) for dim in a.types[a.output_sources[out_name].key].shape]
    assert list(got.shape)[1:] == static[1:]
    assert estimators.fitted_size(model) > 0


@pytest.mark.parametrize("ops", ["tree.DecisionTreeClassifier", "linear.Ridge", "cluster.KMeans", "prep.PCA"])
def test_generated_code_runs_and_matches_the_pipeline(ops: str) -> None:
    nodes = [_node("scale", "prep.StandardScaler"), _node("m", ops, **({"n_components": 2} if "PCA" in ops else {}))]
    a = analyze(_package(nodes))
    assert not a.errors
    source = generate(a)["files"]["model.py"]
    assert "from sklearn.pipeline import Pipeline" in source and "import torch" not in source
    module = types.ModuleType("generated_estimator")
    exec(compile(source, "<generated>", "exec"), module.__dict__)
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(50, FEATURES)), np.arange(50) % 2
    generated = module.build_model().fit(x, y)
    plan = estimators.plan_of(a)
    direct = estimators.build_pipeline(plan).fit(x, y)
    np.testing.assert_allclose(module.run(generated, x)["y"], estimators.model_outputs(plan, direct, x)["y"])


# ---- validation ---------------------------------------------------------------------------------------------------


def test_mixing_with_neural_network_components_is_refused() -> None:
    p = _package(
        [
            {"id": "lin", "op": "core.nn.Linear", "params": {"in_features": FEATURES, "out_features": 4}},
            _node("m", "tree.DecisionTreeRegressor"),
        ],
        edges=[{"src": "$in:x", "dst": "lin:x"}, {"src": "lin:out", "dst": "m:x"}, {"src": "m:pred", "dst": "$out:y"}],
    )
    a = analyze(p)
    e = next(d for d in a.errors if d.code == "E-EST-001")
    assert e.node == "lin" and "cannot share a graph" in e.message
    with pytest.raises(GraphTrainingError, match=r"E-EST-001|error"):
        _train(p, Path("missing.csv"), Path("out"))


def test_chain_rules_one_model_last_and_outputs_from_it() -> None:
    two = analyze(_package([_node("a", "tree.DecisionTreeRegressor"), _node("b", "linear.Ridge")]))
    assert {"E-EST-002"} <= {d.code for d in two.errors}
    order = analyze(
        _package(
            [_node("m", "linear.Ridge"), _node("s", "prep.StandardScaler")],
            edges=[{"src": "$in:x", "dst": "m:x"}, {"src": "m:pred", "dst": "s:x"}, {"src": "s:out", "dst": "$out:y"}],
        )
    )
    assert any(d.code == "E-EST-002" and "last step" in d.message for d in order.errors)
    side = analyze(
        _package(
            [_node("s", "prep.StandardScaler"), _node("m", "linear.Ridge")],
            edges=[{"src": "$in:x", "dst": "s:x"}, {"src": "$in:x", "dst": "m:x"}, {"src": "m:pred", "dst": "$out:y"}],
        )
    )
    assert side.errors


def test_dtype_rank_and_pca_width_are_checked() -> None:
    assert "E-DTYPE-001" in {d.code for d in analyze(_package([_node("m", "linear.Ridge")], dtype="int64")).errors}
    wide = analyze(_package([_node("p", "prep.PCA", n_components=9)]))
    e = next(d for d in wide.errors if d.code == "E-SHAPE-002")
    assert e.fixes and e.fixes[0]["op"]["value"] == FEATURES


def test_scale_sensitive_estimator_without_scaler_warns() -> None:
    assert "W-EST-101" in {d.code for d in analyze(_package([_node("m", "svm.SVC")])).diagnostics}
    scaled = analyze(_package([_node("s", "prep.StandardScaler"), _node("m", "svm.SVC")]))
    assert "W-EST-101" not in {d.code for d in scaled.diagnostics}


# ---- training -----------------------------------------------------------------------------------------------------


def test_classifier_trains_saves_safely_and_serves(tmp_path: Path) -> None:
    data = _classification_csv(tmp_path / "c.csv")
    package = _package([_node("scale", "prep.StandardScaler"), _node("lr", "linear.LogisticRegression")])
    reports: list[str] = []
    result = _train(
        package,
        data,
        tmp_path / "out",
        RunHooks(report=lambda p, m, x: reports.append(m)),
        target_column="label",
        cv_folds=3,
    )
    assert result["task"] == "classification" and result["model_format"] == estimator_runtime.FORMAT
    assert result["metrics"]["val_accuracy"] > 0.9 and "val_auc" in result["metrics"]
    assert (
        result["cross_validation"]["folds"] == 3
        and len(result["cross_validation"]["metrics"]["accuracy"]["folds"]) == 3
    )
    assert result["parameters"]["total"] > 0 and any("fold" in m for m in reports)
    out = tmp_path / "out"
    assert {f.name for f in out.iterdir()} >= {
        "model.skops",
        "model.py",
        "graph.json",
        "spec.json",
        "metrics.json",
        "input_reference.json",
    }
    assert graph_runtime.is_graph_model(out)
    gm = graph_runtime.load(out)  # dispatches to the estimator runtime
    rows = [{f"f{i}": 1.5 for i in range(FEATURES)}, [-2.0] * FEATURES]
    preds = gm.predict_rows(rows)
    assert [p["label"] for p in preds] == ["yes", "no"] and preds[0]["top"][0]["label"] == "yes"
    with pytest.raises(graph_runtime.GraphInputError, match="missing"):
        gm.predict_rows([{"f0": 1}])
    # evaluation scores the held-out rows and reuses the classification report
    ev = evaluate_graph_model(str(out), str(data))
    assert ev["split"] == "validation" and ev["metrics"]["accuracy"] > 0.9 and "macro_f1" in ev["metrics"]
    assert headline(ev).startswith("accuracy")
    assert ev["leakage_check"]["status"] == "passed" and {"Class: no", "Class: yes"} <= {s["name"] for s in ev["slices"]}
    copied = pd.concat([pd.read_csv(data)] * 2, ignore_index=True)  # every row twice: the training rows come back
    copied.to_csv(tmp_path / "twice.csv", index=False)
    assert evaluate_graph_model(str(out), str(tmp_path / "twice.csv"))["leakage_check"]["status"] == "failed"


def test_model_file_is_hash_and_type_checked(tmp_path: Path) -> None:
    data = _classification_csv(tmp_path / "c.csv")
    out = tmp_path / "out"
    _train(_package([_node("t", "tree.DecisionTreeClassifier", max_depth=3)]), data, out, target_column="label")
    spec = json.loads((out / "spec.json").read_text())
    assert spec["format"] == "mgir-sklearn" and len(spec["model_sha256"]) == 64
    (out / "model.skops").write_bytes((out / "model.skops").read_bytes() + b" ")
    with pytest.raises(graph_runtime.GraphInputError, match="changed"):
        estimator_runtime.load(out)
    # a pickle (the unsafe format) is not a skops archive and never reaches pickle.load
    import pickle
    import zipfile

    evil = tmp_path / "evil.skops"
    evil.write_bytes(pickle.dumps({"a": 1}))
    assert not zipfile.is_zipfile(evil)
    with pytest.raises(Exception, match=r"(?i)zip|file|archive"):
        estimator_runtime.load_model(evil)


def test_foreign_types_are_refused(tmp_path: Path) -> None:
    from skops.io import dump

    path = tmp_path / "foreign.skops"
    dump(
        {"f": types.SimpleNamespace},
        path,
    )  # a type outside the allowed libraries
    with pytest.raises(graph_runtime.GraphInputError, match=r"trust"):
        estimator_runtime.load_model(path)


def test_regressor_task_mismatch_and_missing_target_are_clear(tmp_path: Path) -> None:
    c = _classification_csv(tmp_path / "c.csv")
    r = _regression_csv(tmp_path / "r.csv")
    with pytest.raises(GraphTrainingError, match=r"E-EST-005.*regression model.*classification"):
        _train(_package([_node("m", "linear.Ridge")]), c, tmp_path / "o1", target_column="label")
    with pytest.raises(GraphTrainingError, match=r"E-EST-005.*classification model"):
        _train(_package([_node("m", "tree.DecisionTreeClassifier")]), r, tmp_path / "o2", task="regression")
    with pytest.raises(GraphTrainingError, match="Target column 'nope'"):
        _train(_package([_node("m", "linear.Ridge")]), r, tmp_path / "o3", target_column="nope")
    with pytest.raises(GraphTrainingError, match="graph input must be"):
        _train(_package([_node("m", "linear.Ridge")], features=3), r, tmp_path / "o4")


def test_regressor_and_clustering_train_and_evaluate(tmp_path: Path) -> None:
    r = _regression_csv(tmp_path / "r.csv")
    res = _train(_package([_node("m", "linear.Ridge", alpha=0.1)]), r, tmp_path / "reg")
    assert res["task"] == "regression" and res["metrics"]["val_r2"] > 0.99
    ev = evaluate_graph_model(str(tmp_path / "reg"), str(r))
    assert ev["metrics"]["r2"] > 0.99 and "rmse" in ev["metrics"]
    km = _train(
        _package([_node("s", "prep.StandardScaler"), _node("k", "cluster.KMeans", n_clusters=3)]),
        r,
        tmp_path / "km",
        target_column="price",
    )
    assert km["task"] == "clustering" and "val_silhouette" in km["metrics"]
    preds = graph_runtime.load(tmp_path / "km").predict_rows([[0.0] * FEATURES])
    assert 0 <= preds[0]["cluster"] < 3
    ev = evaluate_graph_model(str(tmp_path / "km"), str(r))
    assert ev["task"] == "clustering" and "silhouette" in ev["metrics"] and "clusters" in headline(ev)
    pca = _train(_package([_node("p", "prep.PCA", n_components=2)]), r, tmp_path / "pca", target_column="price")
    assert pca["metrics"]["val_explained_variance"] > 0


def test_stop_between_chunks_keeps_the_partial_model(tmp_path: Path) -> None:
    data = _classification_csv(tmp_path / "c.csv")
    calls = {"n": 0}

    def control() -> str | None:
        calls["n"] += 1
        return "stopped" if calls["n"] >= 4 else None  # let the first chunks run

    package = _package([_node("rf", "ensemble.RandomForestClassifier", n_estimators=40)])
    res = _train(package, data, tmp_path / "out", RunHooks(control=control), target_column="label")
    assert res["stopped_early"] and res["stop_reason"] == "stopped" and res["model_saved"]
    assert not res["estimator"]["fit_complete"]
    assert 0 < len(estimator_runtime.load(tmp_path / "out").model[-1].estimators_) < 40


def test_stop_before_fitting_saves_nothing_and_stop_after_fit_keeps_the_model(tmp_path: Path) -> None:
    data = _classification_csv(tmp_path / "c.csv")
    package = _package([_node("t", "tree.DecisionTreeClassifier")])
    res = _train(package, data, tmp_path / "none", RunHooks(control=lambda: "stopped"), target_column="label")
    assert res["stopped_early"] and not res["model_saved"] and not (tmp_path / "none").exists()
    seen = {"n": 0}

    def late() -> str | None:
        seen["n"] += 1
        return "stopped" if seen["n"] >= 2 else None  # passes the pre-fit check, trips after the single fit call

    res = _train(package, data, tmp_path / "kept", RunHooks(control=late), target_column="label")
    assert res["stopped_early"] and res["model_saved"] and (tmp_path / "kept" / "model.skops").is_file()


def test_pause_waits_then_resumes(tmp_path: Path) -> None:
    data = _regression_csv(tmp_path / "r.csv")
    states = iter(["paused", "paused", None])
    res = _train(
        _package([_node("m", "linear.LinearRegression")]),
        data,
        tmp_path / "out",
        RunHooks(control=lambda: next(states, None)),
    )
    assert not res["stopped_early"] and res["model_saved"]


def test_boosting_runs_in_chunks_and_matches_a_plain_fit(tmp_path: Path) -> None:
    from sklearn.ensemble import HistGradientBoostingRegressor

    data = _regression_csv(tmp_path / "r.csv")
    steps: list[str] = []
    res = _train(
        _package([_node("g", "ensemble.HistGradientBoostingRegressor", max_iter=30)]),
        data,
        tmp_path / "out",
        RunHooks(report=lambda p, m, x: steps.append(m)),
    )
    assert sum("max_iter" in m for m in steps) == 10
    em = estimator_runtime.load(tmp_path / "out")
    assert em.model[-1].n_iter_ == 30 and res["metrics"]["val_r2"] > 0.8
    assert em.model[-1].get_params()["warm_start"] is False
    frame = pd.read_csv(data)
    plain = HistGradientBoostingRegressor(max_iter=30, random_state=0, early_stopping=False)
    x = frame.drop(columns="price").to_numpy(dtype=np.float32)
    from backend.core.engines.ml.modalities.data import split_indices

    _, train_idx = split_indices(len(x), 0.2, 42)
    plain.fit(x[train_idx], frame["price"].to_numpy(dtype=np.float32)[train_idx])
    np.testing.assert_allclose(em.model.predict(x), plain.predict(x), rtol=1e-4, atol=1e-4)


def test_unsupervised_cv_is_skipped_and_images_are_refused(tmp_path: Path) -> None:
    r = _regression_csv(tmp_path / "r.csv")
    msgs: list[str] = []
    _train(
        _package([_node("k", "cluster.KMeans", n_clusters=2)]),
        r,
        tmp_path / "km",
        RunHooks(report=lambda p, m, x: msgs.append(m)),
        target_column="price",
        cv_folds=3,
    )
    assert any("skipped" in m for m in msgs)
    images = tmp_path / "imgs"
    (images / "a").mkdir(parents=True)
    with pytest.raises(GraphTrainingError):
        _train(_package([_node("m", "linear.Ridge")]), images, tmp_path / "o")


def test_optimization_gates_non_onnx_and_missing_skl2onnx(tmp_path: Path) -> None:
    from backend.core.engines.ml.optimization.graph_model import optimize_graph_model

    data = _regression_csv(tmp_path / "r.csv")
    _train(_package([_node("m", "linear.Ridge")]), data, tmp_path / "out")
    with pytest.raises(ValueError, match="neural-network weights"):
        optimize_graph_model(str(tmp_path / "out"), tmp_path / "q", "quantization")
    import importlib.util

    if importlib.util.find_spec("skl2onnx") is None:
        from first_party_plugins import registered

        from backend.core.engines.ml.optimization.methods import OPTIMIZATIONS, run_method

        with registered("modelwright-onnx"), pytest.raises(ValueError, match="skl2onnx"):
            run_method(OPTIMIZATIONS.get("onnx"), str(tmp_path / "out"), tmp_path / "q", 0.0, None, lambda p, m: None)


def test_deploy_context_uses_the_sklearn_server_without_torch(tmp_path: Path) -> None:
    from backend.core.engines.ml.serving.deploy import build_context, usage

    data = _regression_csv(tmp_path / "r.csv")
    _train(_package([_node("m", "linear.Ridge")]), data, tmp_path / "out")
    ctx = build_context(str(tmp_path / "out"), tmp_path / "ctx")
    docker = (ctx / "Dockerfile").read_text()
    assert "scikit-learn==" in docker and "skops==" in docker and "torch" not in docker
    assert {f.name for f in ctx.iterdir()} >= {"estimator_runtime.py", "graph_runtime.py", "server.py", "model"}
    assert "estimator_runtime.load" in (ctx / "server.py").read_text()
    assert "predict" in usage("http://x", str(tmp_path / "out"))


def test_server_app_predicts_without_docker(tmp_path: Path) -> None:
    """The container's server module run in-process against a trained model folder."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from backend.core.engines.ml.serving.deploy import build_context

    data = _classification_csv(tmp_path / "c.csv")
    _train(_package([_node("t", "tree.DecisionTreeClassifier")]), data, tmp_path / "out", target_column="label")
    ctx = build_context(str(tmp_path / "out"), tmp_path / "ctx")
    import importlib
    import os
    import sys

    sys.path.insert(0, str(ctx))
    os.environ["MODEL_DIR"] = str(ctx / "model")
    try:
        for name in ("server", "server_metrics", "input_stats", "estimator_runtime", "graph_runtime"):
            sys.modules.pop(name, None)
        server = importlib.import_module("server")
        client = TestClient(server.app)
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/info").json()["task"] == "classification"
        body = client.post("/predict", json={"inputs": [[2.0] * FEATURES, [-2.0] * FEATURES]}).json()
        assert [p["label"] for p in body["predictions"]] == ["yes", "no"]
        assert client.post("/predict", json={"inputs": [[1.0]]}).status_code == 400
    finally:
        sys.path.remove(str(ctx))
        for name in ("server", "server_metrics", "input_stats", "estimator_runtime", "graph_runtime"):
            sys.modules.pop(name, None)


def test_project_export_is_gated() -> None:
    from backend.core.engines.model_studio.export import export_project

    with pytest.raises(ValueError, match="estimator graphs"):
        export_project(_package([_node("m", "linear.Ridge")]))
