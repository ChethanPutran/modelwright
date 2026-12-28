"""Plugin system (d18 §6): manifest validation, entry-point and folder plugins, enable/disable, failure isolation."""

from __future__ import annotations

import json
import sys
import textwrap
from collections.abc import Awaitable, Callable, Iterator
from importlib.metadata import EntryPoint
from pathlib import Path
from typing import get_args

import pytest
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient

import backend.core.features.plugins as plugins_module
from backend.api.routes import plugins as plugin_routes
from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.components import CATEGORIES, COMPONENTS, get_component
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.validator import analyze, report
from backend.core.features.plugins.manifest import PluginKindId, PluginManifest, compatibility
from backend.core.features.plugins.registry import PluginRegistry
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity.store import Principal

GOOD = """
from backend.core.engines.model_studio.components import Component, Param, PortSpec

MANIFEST = {
    "name": "acme-layers",
    "version": "0.3.1",
    "description": "Scale layer",
    "kinds": ["component"],
}


def _rule(env, p, i):
    return {"out": i["x"]}


def register(context):
    context.register_components(
        [
            Component(
                id="plugin.acme.Scale",
                version=1,
                category="acme",
                label="Scale",
                summary="Multiplies by a constant",
                inputs=[PortSpec("x")],
                outputs=["out"],
                params=[Param("factor", "float", default=2.0, description="Multiplier")],
                rule=_rule,
                member=lambda p: f"AcmeScale({p['factor']!r})",
                call=lambda p, ins, ref: f"{ref}({ins['x']})",
                helpers=("AcmeScale",),
                helper_sources={
                    "AcmeScale": "class AcmeScale(nn.Module):\\n"
                    "    def __init__(self, factor):\\n        super().__init__()\\n        self.factor = factor\\n"
                    "    def forward(self, x):\\n        return x * self.factor"
                },
            )
        ],
        [{"id": "acme", "label": "Acme"}],
    )
"""

HALF_BROKEN = """
from backend.core.engines.model_studio.components import Component, PortSpec
MANIFEST = {"name": "half-broken", "version": "1.0.0", "kinds": ["component"]}


def register(context):
    context.register_components(
        [Component(id="plugin.half.A", version=1, category="x", label="A", summary="", inputs=[PortSpec("x")],
                   outputs=["out"], params=[], rule=lambda e, p, i: {"out": i["x"]})],
        [{"id": "half", "label": "Half"}],
    )
    raise RuntimeError("plugin bug after registering")
"""

NEEDS_PERMISSION = """
MANIFEST = {"name": "net-plugin", "version": "1.0.0", "kinds": ["component"],
            "permissions": [{"id": "network", "detail": "Fetch records"}]}


def register(context):
    context.register_components([], [])
"""

FUTURE_API = (
    'MANIFEST = {"name": "future", "version": "1.0.0", "kinds": ["component"], "plugin_api": "9.0"}\n'
    "def register(context):\n    pass\n"
)
BAD_MANIFEST = 'MANIFEST = {"name": "Bad Name", "version": "x", "kinds": []}\ndef register(context):\n    pass\n'
IMPORT_ERROR = "raise ImportError('missing dependency')\n"
CONNECTOR = (
    'MANIFEST = {"name": "conn", "version": "1.0.0", "kinds": ["connector"]}\ndef register(context):\n    pass\n'
)


@pytest.fixture
def packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A folder of fake plugin packages on sys.path; modules are forgotten afterwards."""
    root = tmp_path / "site"
    root.mkdir()
    monkeypatch.syspath_prepend(str(root))
    before = set(sys.modules)
    yield root
    for name in set(sys.modules) - before:
        sys.modules.pop(name, None)
    for component_ref in [r for r in COMPONENTS if r.startswith("plugin.")]:
        COMPONENTS.pop(component_ref)
    CATEGORIES[:] = [c for c in CATEGORIES if c["id"] not in {"acme", "half"}]


def _package(root: Path, module: str, source: str) -> EntryPoint:
    (root / f"{module}.py").write_text(textwrap.dedent(source), encoding="utf-8")
    return EntryPoint(name=module, value=module, group="modelwright.plugins")


def _registry(tmp_path: Path, points: list[EntryPoint], **kwargs: bool) -> PluginRegistry:
    return PluginRegistry(tmp_path / "plugins", entry_point_source=lambda: points, **kwargs)


def _model(op: str) -> ModelPackage:
    return ModelPackage.model_validate(
        {
            "name": "p",
            "symbols": {"B": {"example": 2}},
            "submodels": {"model": {"definition": "Model"}},
            "definitions": {
                "Model": {
                    "inputs": [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 4]}}],
                    "outputs": [{"name": "y"}],
                    "nodes": [{"id": "s", "uid": "s", "op": op, "params": {"factor": 3.0}}],
                    "edges": [{"src": "$in:x", "dst": "s:x"}, {"src": "s:out", "dst": "$out:y"}],
                }
            },
        }
    )


def test_manifest_is_validated_and_checked_for_compatibility() -> None:
    ok = PluginManifest.model_validate({"name": "a-b", "version": "1.2.3", "kinds": ["component"]})
    assert compatibility(ok) is None
    for bad in (
        {"name": "A", "version": "1.0.0", "kinds": ["component"]},
        {"name": "a", "version": "one", "kinds": ["component"]},
        {"name": "a", "version": "1.0.0", "kinds": []},
        {"name": "a", "version": "1.0.0", "kinds": ["component", "component"]},
        {"name": "a", "version": "1.0.0", "kinds": ["component"], "entry": "../x.py"},
        {"name": "a", "version": "1.0.0", "kinds": ["component"], "extra": 1},
    ):
        with pytest.raises(ValueError):
            PluginManifest.model_validate(bad)
    # API 2.0 only added kinds: a plugin written for any 1.x still loads (D27 §7).
    for loads in ("1.0", "1.9", "2.0"):
        assert compatibility(ok.model_copy(update={"plugin_api": loads})) is None
    for refused in ("0.9", "2.1", "3.0"):
        assert "plugin API" in (compatibility(ok.model_copy(update={"plugin_api": refused})) or "")
    # Every kind the manifest names now has a registry; a kind from a newer platform still has none here.
    assert "no registry" in (compatibility(ok.model_copy(update={"kinds": ["viewer"]})) or "")


def test_plugin_components_load_validate_and_generate_code_then_unload(tmp_path: Path, packages: Path) -> None:
    registry = _registry(tmp_path, [_package(packages, "fake_acme", GOOD)])
    registry.startup()
    ((record, entry),) = registry.records()
    assert record.status == "loaded" and entry["enabled"] is True
    assert record.source_type == "pip"
    component = get_component("plugin.acme.Scale@1")
    assert component is not None
    assert any(c["id"] == "acme" for c in CATEGORIES)
    package = _model("plugin.acme.Scale@1")
    result = report(analyze(package))
    assert result["valid"], result["diagnostics"]
    source = generate(analyze(package))["files"]["model.py"]
    assert "class AcmeScale(nn.Module)" in source
    registry.update("acme-layers", False, None)
    assert get_component("plugin.acme.Scale@1") is None
    assert not any(c["id"] == "acme" for c in CATEGORIES)
    assert registry.get("acme-layers").status == "disabled"
    registry.update("acme-layers", True, None)
    assert get_component("plugin.acme.Scale@1") is not None
    # The choice survives a restart.
    registry.update("acme-layers", False, None)
    again = _registry(tmp_path, [_package(packages, "fake_acme", GOOD)])
    again.startup()
    assert again.get("acme-layers").status == "disabled"
    assert get_component("plugin.acme.Scale@1") is None


def test_broken_plugins_are_isolated_and_rolled_back(
    tmp_path: Path, packages: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.features.plugins import manifest

    # As on a platform version without the connector registry (every declared kind has one now).
    monkeypatch.setattr(manifest, "SUPPORTED_KINDS", manifest.SUPPORTED_KINDS - {"connector"})
    points = [
        _package(packages, "fake_half", HALF_BROKEN),
        _package(packages, "fake_bad_manifest", BAD_MANIFEST),
        _package(packages, "fake_import_error", IMPORT_ERROR),
        _package(packages, "fake_good", GOOD),
        _package(packages, "fake_conn", CONNECTOR),
        _package(packages, "fake_future", FUTURE_API),
    ]
    registry = _registry(tmp_path, points)
    registry.startup()  # must not raise
    by_id = {r.plugin_id: r for r, _ in registry.records()}
    assert by_id["acme-layers"].status == "loaded"
    assert by_id["half-broken"].status == "failed" and "plugin bug" in (by_id["half-broken"].error or "")
    assert get_component("plugin.half.A@1") is None, "a failed register is rolled back"
    assert not any(c["id"] == "half" for c in CATEGORIES)
    assert by_id["conn"].status == "incompatible" and by_id["future"].status == "incompatible"
    unreadable = {f["name"]: f["error"] for f in registry.failures()}
    assert set(unreadable) == {"fake_bad_manifest", "fake_import_error"}
    assert "missing dependency" in unreadable["fake_import_error"]


def test_a_plugin_cannot_shadow_core_components_or_use_undeclared_kinds(tmp_path: Path, packages: Path) -> None:
    shadow = GOOD.replace('"plugin.acme.Scale"', '"core.nn.Linear"').replace("acme-layers", "shadow")
    registry = _registry(tmp_path, [_package(packages, "fake_shadow", shadow)])
    registry.startup()
    record = registry.get("shadow")
    assert record.status == "failed" and "must start with" in (record.error or "")
    target = GOOD.replace("acme-layers", "no-kind").replace('"kinds": ["component"]', '"kinds": ["deployment_target"]')
    other = _registry(tmp_path / "other", [_package(packages, "fake_nokind", target)])
    other.startup()
    assert "does not declare the kind" in (other.get("no-kind").error or "")
    assert get_component("plugin.acme.Scale@1") is None


def test_two_plugins_cannot_register_the_same_component(tmp_path: Path, packages: Path) -> None:
    clash = GOOD.replace("acme-layers", "clash")
    registry = _registry(tmp_path, [_package(packages, "fake_a", GOOD), _package(packages, "fake_b", clash)])
    registry.startup()
    states = {r.plugin_id: r.status for r, _ in registry.records()}
    assert states == {"acme-layers": "loaded", "clash": "failed"}
    assert get_component("plugin.acme.Scale@1") is not None


def test_permissions_must_be_approved_before_a_plugin_loads(tmp_path: Path, packages: Path) -> None:
    from backend.core.features.plugins.registry import PluginStateError

    registry = _registry(tmp_path, [_package(packages, "fake_net", NEEDS_PERMISSION)])
    registry.startup()
    assert registry.get("net-plugin").status == "disabled"  # asks for permissions: starts disabled
    with pytest.raises(PluginStateError, match="Approve"):
        registry.update("net-plugin", True, None)
    with pytest.raises(PluginStateError, match="does not ask"):
        registry.update("net-plugin", None, ["gpu"])
    record, entry = registry.update("net-plugin", True, ["network"])
    assert record.status == "loaded" and entry["approved"] == ["network"]
    # A hand-edited state file cannot enable it without approval.
    state_file = tmp_path / "plugins" / "state.json"
    state = json.loads(state_file.read_text())
    state["net-plugin"]["approved"] = []
    state_file.write_text(json.dumps(state))
    fresh = _registry(tmp_path, [_package(packages, "fake_net", NEEDS_PERMISSION)])
    fresh.startup()
    assert fresh.get("net-plugin").status == "disabled"


def test_folder_plugins_need_the_setting_and_an_admin_to_enable_them(tmp_path: Path) -> None:
    folder = tmp_path / "plugins" / "dir-plugin"
    folder.mkdir(parents=True)
    (folder / "plugin.json").write_text(
        json.dumps({"name": "dir-plugin", "version": "0.1.0", "kinds": ["component"], "entry": "main.py"})
    )
    (folder / "main.py").write_text(
        GOOD.split("def _rule")[0].replace("MANIFEST", "_M") + "def register(context):\n    pass\n"
    )
    off = PluginRegistry(tmp_path / "plugins", entry_point_source=lambda: [])
    off.startup()
    assert off.records() == []
    on = PluginRegistry(tmp_path / "plugins", allow_directory=True, entry_point_source=lambda: [])
    on.startup()
    record = on.get("dir-plugin")
    assert record.source_type == "directory" and record.status == "disabled"  # code in RUNTIME_PATH: admin must enable
    loaded, _ = on.update("dir-plugin", True, None)
    assert loaded.status == "loaded"
    on.update("dir-plugin", False, None)
    assert "modelwright_plugin_dir_plugin" not in sys.modules


def test_a_folder_plugin_with_a_mismatched_name_or_escaping_entry_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "plugins" / "one"
    folder.mkdir(parents=True)
    (folder / "plugin.json").write_text(json.dumps({"name": "two", "version": "0.1.0", "kinds": ["component"]}))
    escaping = tmp_path / "plugins" / "three"
    escaping.mkdir()
    (escaping / "plugin.json").write_text(
        json.dumps({"name": "three", "version": "0.1.0", "kinds": ["component"], "entry": "../one/x.py"})
    )
    registry = PluginRegistry(tmp_path / "plugins", allow_directory=True, entry_point_source=lambda: [])
    registry.startup()
    assert registry.records() == []
    assert {f["name"] for f in registry.failures()} == {"one", "three"}


def test_a_corrupt_state_file_does_not_stop_startup(tmp_path: Path, packages: Path) -> None:
    (tmp_path / "plugins").mkdir()
    (tmp_path / "plugins" / "state.json").write_text("{not json")
    registry = _registry(tmp_path, [_package(packages, "fake_acme", GOOD)])
    registry.startup()
    assert registry.get("acme-layers").status == "loaded"


def test_a_failing_entry_point_listing_does_not_stop_startup(tmp_path: Path) -> None:
    def explode() -> list[EntryPoint]:
        raise OSError("broken metadata")

    registry = PluginRegistry(tmp_path / "plugins", entry_point_source=explode)
    registry.startup()
    assert registry.records() == []


def test_plugins_can_be_switched_off_entirely(tmp_path: Path, packages: Path) -> None:
    registry = _registry(tmp_path, [_package(packages, "fake_acme", GOOD)], enabled=False)
    registry.startup()
    assert registry.records() == []


# ---- routes ---------------------------------------------------------------------------------------------------


@pytest.fixture
def client(tmp_path: Path, packages: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    registry = _registry(
        tmp_path, [_package(packages, "fake_acme", GOOD), _package(packages, "fake_net", NEEDS_PERMISSION)]
    )
    monkeypatch.setattr(plugins_module, "_registry", registry)
    registry.startup()
    app = FastAPI()

    @app.middleware("http")
    async def caller(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        role = request.headers.get("x-role", "admin")
        request.state.principal = Principal(subject="u", name="Asha", role=role, via="test", user_id="u_asha")
        request.state.project_id = "default"
        return await call_next(request)

    app.include_router(plugin_routes.router, prefix="/api/v1")
    yield TestClient(app)


def test_list_register_and_update_routes(client: TestClient) -> None:
    catalog = client.get("/api/v1/plugins").json()
    assert catalog["plugin_api_version"] == "2.0"
    assert [p["id"] for p in catalog["items"]] == ["acme-layers", "net-plugin"]
    acme = catalog["items"][0]
    assert acme["status"] == "loaded" and acme["source"] == {"type": "pip", "ref": "fake_acme"}
    net = client.patch("/api/v1/plugins/net-plugin", json={"enabled": True})
    assert net.status_code == 422 and "Approve" in net.json()["detail"]
    done = client.patch("/api/v1/plugins/net-plugin", json={"enabled": True, "approve_permissions": ["network"]})
    assert done.status_code == 200 and done.json()["status"] == "loaded"
    assert done.json()["permissions"] == [{"id": "network", "detail": "Fetch records", "approved": True}]
    assert client.patch("/api/v1/plugins/nope", json={"enabled": False}).status_code == 404
    off = client.patch("/api/v1/plugins/acme-layers", json={"enabled": False}).json()
    assert off["status"] == "disabled" and off["enabled"] is False
    assert client.post("/api/v1/plugins", json={"source": "fake_acme"}).json()["id"] == "acme-layers"
    assert client.post("/api/v1/plugins", json={"source": "missing"}).status_code == 404
    remote = client.post("/api/v1/plugins", json={"source": "git+https://example.com/x.git"})
    assert remote.status_code == 422 and "does not download" in remote.json()["detail"]


NEWER_KINDS = (
    'MANIFEST = {"name": "gym-pack", "version": "1.0.0", "kinds": ["environment", "content"]}\n'
    "def register(context):\n    pass\n"
)


def test_plugins_of_the_api_2_kinds_are_listed(tmp_path: Path, packages: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ISS-0643: a plugin declaring a plugin API 2.0 kind (the rl plugin's environment, content) broke GET /plugins."""
    registry = _registry(tmp_path, [_package(packages, "fake_gym", NEWER_KINDS)])
    monkeypatch.setattr(plugins_module, "_registry", registry)
    registry.startup()
    app = FastAPI()
    app.include_router(plugin_routes.router, prefix="/api/v1")
    response = TestClient(app).get("/api/v1/plugins")
    assert response.status_code == 200
    body = response.json()
    assert body["items"][0]["kinds"] == ["environment", "content"]
    labelled = {k["id"] for k in body["kinds"]}
    assert set(get_args(PluginKindId)) == labelled


def test_only_admins_change_plugins(client: TestClient) -> None:
    assert auth.action_for("PATCH", "/plugins/x") == "admin"
    assert auth.action_for("POST", "/plugins") == "admin"
    assert auth.action_for("GET", "/plugins") == "read"
    assert (
        client.patch("/api/v1/plugins/acme-layers", json={"enabled": False}, headers={"x-role": "viewer"}).status_code
        == 403
    )
    assert client.post("/api/v1/plugins", json={"source": "x"}, headers={"x-role": "editor"}).status_code == 403


def test_a_process_other_than_the_api_loads_plugins_without_writing_their_state(tmp_path: Path, packages: Path) -> None:
    """A preview or a pipeline worker (``persist=False``): a plugin it has not seen gets the default entry (an
    installed package asking for nothing is enabled), and the state file stays as it was (ISS-0554)."""
    from backend.core.features.data_pipelines import frameworks

    point = _package(
        packages,
        "frames_pack",
        """
        from backend.core.features.data_pipelines.frameworks import DataFramework

        MANIFEST = {"name": "frames-pack", "version": "1.0.0", "kinds": ["data_framework"]}


        def register(context):
            context.register_data_framework(DataFramework("frames", "Frames", supports=lambda step: False))
        """,
    )
    registry = _registry(tmp_path, [point])
    try:
        registry.startup(persist=False)
        assert registry.get("frames-pack").status == "loaded" and "frames" in frameworks.FRAMEWORKS
        assert not (tmp_path / "plugins" / "state.json").exists()
    finally:
        registry.update("frames-pack", enabled=False, approve=None)
    assert "frames" not in frameworks.FRAMEWORKS


def test_a_shipped_manifest_is_read_without_importing_and_the_module_loads_only_when_enabled(
    tmp_path: Path, packages: Path
) -> None:
    """ISS-0460: a package with plugin.json beside its module is described without running its code."""
    package = packages / "fake_shipped"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "plugin.py").write_text(
        "import pathlib\n"
        f"pathlib.Path({str(tmp_path / 'imported')!r}).touch()\n"
        "def register(context):\n    context.register_components([], [])\n",
        encoding="utf-8",
    )
    manifest = {"name": "shipped", "version": "1.2.0", "kinds": ["component"],
                "permissions": [{"id": "network", "detail": "Fetch records"}]}
    (package / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    point = EntryPoint(name="shipped", value="fake_shipped.plugin", group="modelwright.plugins")

    registry = _registry(tmp_path, [point])
    registry.startup()
    ((record, entry),) = registry.records()
    assert record.manifest.version == "1.2.0" and record.status == "disabled" and entry["enabled"] is False
    assert not (tmp_path / "imported").exists() and "fake_shipped.plugin" not in sys.modules  # nothing ran

    registry.update("shipped", True, ["network"])
    assert registry.get("shipped").status == "loaded" and (tmp_path / "imported").exists()


def test_a_shipped_manifest_whose_module_has_no_register_fails_when_enabled(tmp_path: Path, packages: Path) -> None:
    package = packages / "fake_no_register"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "plugin.py").write_text("X = 1\n", encoding="utf-8")
    (package / "plugin.json").write_text(
        json.dumps({"name": "no-register", "version": "1.0.0", "kinds": ["component"]}), encoding="utf-8"
    )
    registry = _registry(tmp_path, [EntryPoint(name="nr", value="fake_no_register.plugin", group="modelwright.plugins")])
    registry.startup()  # no permissions: enabled by default, so it is imported now
    record = registry.get("no-register")
    assert record.status == "failed" and "no register(context)" in (record.error or "")


def test_the_first_party_plugins_ship_their_manifest() -> None:
    from backend.core.features.plugins.manifest import PluginManifest

    root = Path(__file__).resolve().parents[3] / "plugins"
    shipped = sorted(root.glob("*/src/*/plugin.json"))
    assert len(shipped) == len(list(root.glob("*/pyproject.toml"))) >= 3
    for path in shipped:
        manifest = PluginManifest.model_validate_json(path.read_text(encoding="utf-8"))
        assert manifest.name == path.parents[2].name  # the package folder, e.g. modelwright-polars
