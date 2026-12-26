"""Model Studio: MGIR validation, shape inference, code generation, dry-run, storage and API."""

from __future__ import annotations

import copy
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.routes import model_studio as routes
from backend.controllers.model_studio_controller import ModelStudioController
from backend.core.engines.model_studio.codegen import CodegenError, generate
from backend.core.engines.model_studio.components import COMPONENTS, catalog
from backend.core.engines.model_studio.dryrun import dry_run
from backend.core.engines.model_studio.expressions import ExpressionError, evaluate
from backend.core.engines.model_studio.mgir import ModelPackage, content_hash
from backend.core.engines.model_studio.store import GraphNotFoundError, ModelGraphStore
from backend.core.engines.model_studio.templates import TEMPLATES, get_template
from backend.core.engines.model_studio.validator import analyze, report


def _template(template_id: str) -> dict[str, Any]:
    template = get_template(template_id)
    assert template is not None
    return copy.deepcopy(template["package"])


def _model(package: dict[str, Any]) -> dict[str, Any]:
    return package["definitions"]["Model"]


def _node(package: dict[str, Any], node_id: str) -> dict[str, Any]:
    return next(n for n in _model(package)["nodes"] if n["id"] == node_id)


def _codes(package: dict[str, Any]) -> list[str]:
    return [d["code"] for d in report(analyze(ModelPackage.model_validate(package)))["diagnostics"]]


def _build(package: dict[str, Any]) -> torch.nn.Module:
    source = generate(analyze(ModelPackage.model_validate(package)))["files"]["model.py"]
    module = types.ModuleType("generated")
    exec(compile(source, "<generated>", "exec"), module.__dict__)
    return module.build_model()


# ---- templates: static analysis agrees with PyTorch ---------------------------------------------------------------


@pytest.mark.parametrize("template", TEMPLATES, ids=lambda t: t["id"])
def test_templates_validate_and_match_pytorch(template: dict[str, Any]) -> None:
    package = copy.deepcopy(template["package"])
    analysis = analyze(ModelPackage.model_validate(package))
    result = report(analysis)
    assert result["valid"], result["diagnostics"]

    model = _build(package)
    assert result["summary"]["parameters"] == sum(p.numel() for p in model.parameters())

    dry = dry_run(analysis)
    assert dry["ok"], dry
    for name, described in result["outputs"].items():
        assert dry["outputs"][name] == described["example"]


def test_generated_code_is_deterministic_and_runs_on_cpu() -> None:
    package = _template("small_resnet_cnn")
    first = generate(analyze(ModelPackage.model_validate(package)))
    second = generate(analyze(ModelPackage.model_validate(copy.deepcopy(package))))
    assert first["files"] == second["files"]
    source = first["files"]["model.py"]
    assert "residual = bn2 + stem_act" in source
    assert "self.stem = nn.Conv2d(3, 32, kernel_size=3, padding=1)" in source

    model = _build(package).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)


def test_display_labels_leave_the_content_hash_and_code_unchanged() -> None:
    package = _template("small_resnet_cnn")
    labelled = copy.deepcopy(package)
    _model(labelled)["inputs"][0]["label"] = "Image input"
    node = _model(labelled)["nodes"][0]
    node["label"], node["note"] = "Stem", "32 · 3×3"
    plain, shown = ModelPackage.model_validate(package), ModelPackage.model_validate(labelled)
    assert shown.definitions["Model"].nodes[0].label == "Stem"
    assert content_hash(shown) == content_hash(plain)
    assert generate(analyze(shown))["files"] == generate(analyze(plain))["files"]


def _probe(nodes: list[dict[str, Any]], edges: list[dict[str, str]]) -> list[dict[str, Any]]:
    package = {
        "name": "probe",
        "symbols": {"B": {"example": 2}},
        "submodels": {"model": {"definition": "Model"}},
        "definitions": {
            "Model": {
                "inputs": [
                    {"name": "x", "type": {"dtype": "float32", "shape": ["B", 768]}},
                    {"name": "age", "type": {"dtype": "float32", "shape": ["B", 1]}},
                ],
                "outputs": [{"name": "y"}],
                "nodes": nodes,
                "edges": edges,
            }
        },
    }
    return list(report(analyze(ModelPackage.model_validate(package)))["diagnostics"])


def test_problems_have_a_headline_a_reason_and_the_shapes() -> None:
    linear = {"id": "lin", "op": "core.nn.Linear@1", "params": {"in_features": 512, "out_features": 4}}
    pool = {"id": "pool", "op": "core.act.ReLU@1", "params": {}, "label": "CLS pool"}
    edges = [{"src": "$in:x", "dst": "pool:x"}, {"src": "pool:out", "dst": "lin:x"}, {"src": "lin:out", "dst": "$out:y"}]
    (shape,) = _probe([pool, linear], edges)
    assert shape["title"] == "Linear in_features 512 does not match its input 768"
    assert shape["detail"] == "CLS pool outputs [B,768], so this layer cannot accept it."
    assert (shape["actual"], shape["expected"]) == ("[B,768]", "[B,512]")
    assert shape["fixes"][0]["label"] == "Set in_features to 768"


def test_missing_input_is_offered_the_one_dangling_output() -> None:
    nodes = [
        {"id": "emb", "op": "core.nn.Linear@1", "params": {"in_features": 1, "out_features": 4}},
        {"id": "drop", "op": "core.nn.Dropout@1", "params": {"p": 0.1}, "label": "Dropout"},
        {"id": "cat", "op": "core.math.concat@1", "params": {"dim": 1}},
    ]
    edges = [
        {"src": "$in:age", "dst": "emb:x"},
        {"src": "emb:out", "dst": "drop:x"},
        {"src": "$in:x", "dst": "cat:a"},
        {"src": "cat:out", "dst": "$out:y"},
    ]
    diagnostics = _probe(nodes, edges)
    (missing,) = [d for d in diagnostics if d["code"] == "E-STRUCT-004"]
    assert missing["title"] == "Missing input on Concat port b"
    assert missing["detail"] == "Concat needs both a and b. The Dropout output is not connected to anything."
    assert missing["fixes"] == [
        {"label": "Connect Dropout output", "op": {"type": "connect", "src": "drop:out", "dst": "cat:b"}}
    ]
    # Connecting it is the fix for the dead branch too, so it is not reported a second time.
    assert not [d for d in diagnostics if d["code"] == "W-STRUCT-101"]


def test_multi_output_lstm_unpacks_used_ports() -> None:
    package = _template("lstm_sequence_classifier")
    source = generate(analyze(ModelPackage.model_validate(package)))["files"]["model.py"]
    assert "lstm_out, (_, _) = self.lstm(x)" in source
    assert "last = lstm_out.select(1, -1)" in source


# ---- broken graphs: each is caught with the right code and location -----------------------------------------------


def _set(node_id: str, **params: Any) -> Any:
    def mutate(p: dict[str, Any]) -> None:
        _node(p, node_id)["params"].update(params)

    return mutate


def _drop_edge(dst: str) -> Any:
    def mutate(p: dict[str, Any]) -> None:
        _model(p)["edges"] = [e for e in _model(p)["edges"] if e["dst"] != dst]

    return mutate


def _add_edge(src: str, dst: str) -> Any:
    def mutate(p: dict[str, Any]) -> None:
        _model(p)["edges"].append({"src": src, "dst": dst})

    return mutate


BROKEN = [
    ("small_resnet_cnn", _set("head", in_features=64), "E-SHAPE-002", "head"),
    ("small_resnet_cnn", _set("conv1", in_channels=16), "E-SHAPE-002", "conv1"),
    ("small_resnet_cnn", _set("bn1", num_features=64), "E-SHAPE-002", "bn1"),
    ("small_resnet_cnn", _set("conv2", out_channels=64, bias=False), "E-SHAPE-002", "bn2"),
    ("small_resnet_cnn", _set("conv1", groups=3), "E-PARAM-002", "conv1"),
    ("small_resnet_cnn", _set("conv1", padding="same", stride=2), "E-PARAM-002", "conv1"),
    ("small_resnet_cnn", _set("conv1", out_channels=0), "E-PARAM-001", "conv1"),
    ("small_resnet_cnn", _set("pool", kernel_size=64), "E-SHAPE-002", "pool"),
    ("small_resnet_cnn", _drop_edge("residual:b"), "E-STRUCT-004", "residual"),
    ("small_resnet_cnn", _add_edge("act1:out", "residual:b"), "E-STRUCT-005", "residual"),
    ("small_resnet_cnn", _add_edge("act2:out", "conv1:x"), "E-STRUCT-005", "conv1"),
    ("mlp_regressor", _set("fc2", in_features=32), "E-SHAPE-002", "fc2"),
    ("mlp_regressor", _set("drop", p=1.5), "E-PARAM-001", "drop"),
    ("mlp_regressor", _add_edge("fc1:nope", "fc2:x"), "E-STRUCT-002", None),
    ("lstm_sequence_classifier", _set("lstm", input_size=16), "E-SHAPE-002", "lstm"),
    ("lstm_sequence_classifier", _set("lstm", bidirectional=True), "E-SHAPE-002", "head"),
    ("lstm_sequence_classifier", _set("last", dim=5), "E-SHAPE-001", "last"),
    ("transformer_text_classifier", _set("block1", nhead=3), "E-PARAM-002", "block1"),
    ("transformer_text_classifier", _set("norm", normalized_shape=64), "E-SHAPE-002", "norm"),
    ("transformer_text_classifier", _set("embed", embedding_dim=64), "E-SHAPE-002", "block1"),
]


@pytest.mark.parametrize(("template_id", "mutate", "code", "node"), BROKEN)
def test_broken_graph_is_reported(template_id: str, mutate: Any, code: str, node: str | None) -> None:
    package = _template(template_id)
    mutate(package)
    diagnostics = report(analyze(ModelPackage.model_validate(package)))["diagnostics"]
    matches = [d for d in diagnostics if d["code"] == code]
    assert matches, diagnostics
    if node is not None:
        assert any(d.get("node") == node for d in matches), matches


def test_shape_fix_suggestion_repairs_the_graph() -> None:
    package = _template("small_resnet_cnn")
    _node(package, "head")["params"]["in_features"] = 64
    diagnostic = next(
        d for d in report(analyze(ModelPackage.model_validate(package)))["diagnostics"] if d["code"] == "E-SHAPE-002"
    )
    fix = diagnostic["fixes"][0]["op"]
    assert fix == {"type": "set_param", "param": "in_features", "value": 32, "node": "head"}
    _node(package, fix["node"])["params"][fix["param"]] = fix["value"]
    assert report(analyze(ModelPackage.model_validate(package)))["valid"]


def test_cycle_and_embedding_dtype_are_reported() -> None:
    package = _template("mlp_regressor")
    _model(package)["edges"] = [e for e in _model(package)["edges"] if e["dst"] != "fc1:x"]
    _model(package)["edges"].append({"src": "act2:out", "dst": "fc1:x"})
    assert "E-STRUCT-001" in _codes(package)

    package = _template("transformer_text_classifier")
    _model(package)["inputs"][0]["type"]["dtype"] = "float32"
    result = report(analyze(ModelPackage.model_validate(package)))
    embed = next(d for d in result["diagnostics"] if d["code"] == "E-DTYPE-001")
    assert embed["node"] == "embed" and embed["fixes"]


def test_symbolic_dims_and_broadcast_errors() -> None:
    package = _template("small_resnet_cnn")
    result = report(analyze(ModelPackage.model_validate(package)))
    pool = result["nodes"]["pool"]["outputs"]["out"]
    assert pool["shape"] == ["B", "32", "floor(H/2)", "floor(W/2)"]
    assert pool["example"] == [8, 32, 16, 16]

    package = _template("small_resnet_cnn")
    _node(package, "conv1")["params"]["stride"] = 2  # branch halves H and W, residual add no longer matches
    codes = _codes(package)
    assert "E-SHAPE-003" in codes


def test_unknown_op_reserved_id_and_dead_node() -> None:
    package = _template("mlp_regressor")
    _model(package)["nodes"].append(
        {"id": "spare", "op": "core.nn.Linear@1", "params": {"in_features": 64, "out_features": 3}}
    )
    _model(package)["edges"].append({"src": "act2:out", "dst": "spare:x"})
    assert "W-STRUCT-101" in _codes(package)
    assert report(analyze(ModelPackage.model_validate(package)))["valid"]  # warnings do not block

    _node(package, "spare")["op"] = "core.nn.Nope@1"
    assert "E-STRUCT-007" in _codes(package)

    bad = _template("mlp_regressor")
    _node(bad, "fc1")["id"] = "forward"
    with pytest.raises(ValueError, match="reserved"):
        ModelPackage.model_validate(bad)


def test_codegen_refuses_invalid_graph() -> None:
    package = _template("mlp_regressor")
    _node(package, "fc2")["params"]["in_features"] = 3
    with pytest.raises(CodegenError):
        generate(analyze(ModelPackage.model_validate(package)))


def test_expressions_use_definition_params() -> None:
    package = _template("mlp_regressor")
    _model(package)["params"] = [{"name": "width", "type": "int", "default": 64}]
    _node(package, "fc1")["params"]["out_features"] = "=width"
    _node(package, "fc2")["params"].update(in_features="=width", out_features="=width * 2")
    _node(package, "head")["params"]["in_features"] = "=2 * width"
    assert report(analyze(ModelPackage.model_validate(package)))["valid"]
    package["submodels"]["model"]["args"] = {"width": 32}
    result = report(analyze(ModelPackage.model_validate(package)))
    assert result["valid"]
    assert result["nodes"]["fc2"]["resolved_params"]["out_features"] == 64


@pytest.mark.parametrize("text", ["__import__('os')", "x.__class__", "open('f')", "[i for i in x]", "lambda: 1"])
def test_expressions_reject_unsafe_syntax(text: str) -> None:
    with pytest.raises(ExpressionError):
        evaluate("=" + text, {"x": 1})


def test_expression_arithmetic() -> None:
    assert evaluate("=floor((h - 1) / 2) + 1", {"h": 32}) == 16
    assert evaluate("=c // heads if c > 4 else 1", {"c": 64, "heads": 8}) == 8


# ---- catalog ------------------------------------------------------------------------------------------------------


def test_catalog_is_complete_for_the_editor() -> None:
    data = catalog()
    categories = {c["id"] for c in data["categories"]}
    assert len(data["components"]) == len(COMPONENTS) >= 30
    for manifest in data["components"]:
        assert manifest["category"] in categories
        schema = manifest["params_schema"]
        assert set(schema["required"]) <= set(schema["properties"])
        assert schema["x-order"] == list(schema["properties"])
    conv = next(m for m in data["components"] if m["id"] == "core.nn.Conv2d@1")
    assert conv["params_schema"]["properties"]["in_channels"]["x-infer-from"] == "x:1"


# ---- storage ------------------------------------------------------------------------------------------------------


def test_store_revisions_follow_semantic_changes(tmp_path: Path) -> None:
    store = ModelGraphStore(tmp_path)
    package = ModelPackage.model_validate(_template("mlp_regressor"))
    created = store.create(package)
    graph_id = created["id"]
    assert created["new_revision"] and created["revision"] == content_hash(package)

    moved = package.model_copy(update={"layout": {"Model": {"fc1": [500, 500]}}})
    assert not store.save(graph_id, moved)["new_revision"]
    assert store.get(graph_id)["package"]["layout"]["Model"]["fc1"] == [500, 500]

    data = package.model_dump()
    data["definitions"]["Model"]["nodes"][0]["params"]["out_features"] = 32
    changed = store.save(graph_id, ModelPackage.model_validate(data))
    assert changed["new_revision"] and changed["revision_count"] == 2
    first = store.revisions(graph_id)[-1]["hash"]
    assert store.revision(graph_id, first)["definitions"]["Model"]["nodes"][0]["params"]["out_features"] == 64
    assert [g["id"] for g in store.list()] == [graph_id]

    for bad in ("../etc", "mg_zzzz", "mg_000000000000"):
        with pytest.raises(GraphNotFoundError):
            store.get(bad)
    with pytest.raises(GraphNotFoundError):
        store.revision(graph_id, "sha256:../../x")
    store.delete(graph_id)
    assert store.list() == []


# ---- API ----------------------------------------------------------------------------------------------------------


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    app = FastAPI()
    app.include_router(routes.studio_router, prefix="/api/v1")
    app.include_router(routes.graphs_router, prefix="/api/v1")
    controller = ModelStudioController(ModelGraphStore(tmp_path))
    app.dependency_overrides[routes.get_model_studio_controller] = lambda: controller
    return TestClient(app)


def test_templates_ranked_for_the_wizard(client: TestClient) -> None:
    """ISS-0067: the wizard's "Start from" step gets fitting templates ranked, with badges and size estimates."""
    ranked = client.get(
        "/api/v1/model-studio/templates", params={"modality": "vision", "task_id": "classification"}
    ).json()
    assert [t["id"] for t in ranked] == ["resnet18", "resnet34", "small_resnet_cnn", "vit_tiny", "blank"]
    assert [t["rank_label"] for t in ranked] == ["Best match", "Good", "Good", "Good", "Custom"]
    assert all("package" not in t for t in ranked)
    resnet18, resnet34 = ranked[0], ranked[1]
    # torchvision's resnet18 / resnet34 (1000 classes) have exactly these many parameters.
    assert resnet18["parameters"] == 11_689_512
    assert resnet34["parameters"] == 21_797_672
    assert resnet18["batch_example"] == 32
    assert 0 < resnet18["training_bytes_estimate"] < resnet34["training_bytes_estimate"]
    assert resnet18["description"] and resnet18["modality"] == "vision" and resnet18["pretrained"] is False

    gallery = client.get("/api/v1/model-studio/templates").json()
    assert all(t["package"] for t in gallery) and "rank_label" not in gallery[0]
    assert gallery[0]["parameters"] > 0


def test_api_round_trip(client: TestClient) -> None:
    components = client.get("/api/v1/model-studio/components").json()
    assert any(c["id"] == "core.nn.Linear@1" for c in components["components"])
    templates = client.get("/api/v1/model-studio/templates").json()
    assert {t["id"] for t in templates} >= {"mlp_regressor", "small_resnet_cnn"}
    assert "properties" in client.get("/api/v1/model-studio/schema").json()

    package = _template("small_resnet_cnn")
    result = client.post("/api/v1/model-studio/validate", json={"package": package, "dry_run": True}).json()
    assert result["valid"] and result["dry_run"]["ok"]
    assert all(e["type"] for e in result["edges"])

    code = client.post("/api/v1/model-studio/codegen", json={"package": package}).json()
    assert "class SmallResnetCnn(nn.Module)" in code["files"]["model.py"]

    broken = copy.deepcopy(package)
    _node(broken, "head")["params"]["in_features"] = 7
    response = client.post("/api/v1/model-studio/codegen", json={"package": broken})
    assert response.status_code == 422 and "head" in response.json()["detail"]

    created = client.post("/api/v1/model-graphs", json={"package": package})
    assert created.status_code == 201
    graph_id = created.json()["id"]
    assert client.get(f"/api/v1/model-graphs/{graph_id}").json()["package"]["name"] == "small_resnet_cnn"
    assert client.put(f"/api/v1/model-graphs/{graph_id}", json={"package": broken}).json()["revision_count"] == 2
    assert len(client.get(f"/api/v1/model-graphs/{graph_id}/revisions").json()) == 2
    assert client.get(f"/api/v1/model-graphs/{graph_id}/code").status_code == 422  # working copy is broken
    first = client.get(f"/api/v1/model-graphs/{graph_id}/revisions").json()[-1]["hash"]
    assert client.get(f"/api/v1/model-graphs/{graph_id}/code", params={"revision": first}).status_code == 200
    assert client.get("/api/v1/model-graphs/mg_000000000000").status_code == 404
    assert client.delete(f"/api/v1/model-graphs/{graph_id}").status_code == 204
    assert client.get("/api/v1/model-graphs").json() == []


def test_stale_base_revision_is_a_conflict_not_a_silent_overwrite(client: TestClient) -> None:
    """ISS-0240: two editors load the same revision; the second save is refused (409), an unversioned save still works."""
    package = _template("mlp_regressor")
    created = client.post("/api/v1/model-graphs", json={"package": package}).json()
    graph_id, base = created["id"], created["revision"]
    first = copy.deepcopy(package)
    first["name"] = "first_editor"
    saved = client.put(f"/api/v1/model-graphs/{graph_id}", json={"package": first, "base_revision": base})
    assert saved.status_code == 200
    second = copy.deepcopy(package)
    second["name"] = "second_editor"
    stale = client.put(f"/api/v1/model-graphs/{graph_id}", json={"package": second, "base_revision": base})
    assert stale.status_code == 409 and "saved by someone else" in stale.json()["detail"]
    assert client.get(f"/api/v1/model-graphs/{graph_id}").json()["name"] == "first_editor"
    current = saved.json()["revision"]
    assert client.put(f"/api/v1/model-graphs/{graph_id}", json={"package": second, "base_revision": current}).status_code == 200
    assert client.put(f"/api/v1/model-graphs/{graph_id}", json={"package": first}).status_code == 200


def test_api_rejects_malformed_documents(client: TestClient) -> None:
    package = _template("mlp_regressor")
    _node(package, "fc1")["id"] = "Bad-Id"
    assert client.post("/api/v1/model-studio/validate", json={"package": package}).status_code == 422


def test_3d_components_agree_with_pytorch_on_strides_and_windows() -> None:
    """Conv3d (kernel (1, 3, 3), stride (2, 2, 2)), MaxPool3d (2, 3, 3) and AdaptiveAvgPool3d (2, 1, 1) on [2, 3, 9, 20, 20]."""
    package = _template("small_3d_cnn")
    model = _model(package)
    model["inputs"][0]["type"]["shape"] = ["B", 3, 9, 20, 20]
    _node(package, "conv1")["params"].update({"kernel_size_time": 1, "padding_time": 0, "stride": 2, "stride_time": 2})
    _node(package, "pool1")["params"].update({"kernel_size": 3, "kernel_size_time": 2})
    _node(package, "gap")["params"].update({"output_time": 2})
    _node(package, "head")["params"]["in_features"] = 64
    analysis = analyze(ModelPackage.model_validate(package))
    result = report(analysis)
    assert result["valid"], result["diagnostics"]
    module = _build(package)
    out = module(torch.rand(2, 3, 9, 20, 20))
    assert result["summary"]["parameters"] == sum(p.numel() for p in module.parameters())
    assert list(out.shape) == [2, 2]
    assert module.conv1.kernel_size == (1, 3, 3) and module.conv1.stride == (2, 2, 2)
    assert module.pool1.kernel_size == (2, 3, 3) and module.gap.output_size == (2, 1, 1)


def test_every_component_category_is_in_a_palette_group() -> None:
    from backend.core.engines.model_studio.components import OTHER_GROUP, catalog

    cat = catalog()
    assert cat["groups"][-1] == OTHER_GROUP and len(set(cat["groups"])) == len(cat["groups"])
    assert all(c["group"] in cat["groups"] for c in cat["categories"])
    assert {c["id"]: c["group"] for c in cat["categories"]}["cnn"] == "Layers"
    # A category the groups do not name (a plugin's) still shows, under Other.
    from backend.core.engines.model_studio.components import group_of

    assert group_of("some-plugin-category") == OTHER_GROUP
