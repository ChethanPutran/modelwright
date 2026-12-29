"""Installing the plugins that ship with the platform from the Plugins screen (``features/plugins/installer.py``)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import get_args

import pytest
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient

from backend.api.routes import plugins as routes
from backend.api.schemas.plugins import PluginKindId as ShownKindId
from backend.core.features.plugins import installer as installing
from backend.core.features.plugins.installer import PluginInstaller, PluginInstallError, first_party
from backend.core.features.plugins.manifest import PluginKindId, PluginManifest
from backend.core.features.plugins.registry import PluginRegistry
from backend.core.platform.first_party import FIRST_PARTY, is_installed
from backend.core.tenancy.identity.store import Principal

PLUGIN_SOURCES = Path(__file__).resolve().parents[3] / "plugins"
PLUGIN = "def register(context):\n    pass\n"


@pytest.fixture(autouse=True)
def clean_paths(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Installing changes the import path of the process and of its children; both are put back."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    yield
    sys.modules.pop("fake_rl_plugin", None)


class FakeUv:
    """Stands in for uv: writes what installing the rl plugin would, and remembers the commands."""

    def __init__(self, error: str = "") -> None:
        self.commands: list[list[str]] = []
        self.error = error
        self.pins = ""

    def __call__(self, command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        self.commands.append(command)
        if command[1] == "export":
            return subprocess.CompletedProcess(
                command, 0, "-e ../plugins/x\nnumpy==2.3.1\npolars==1.9.0 ; python_version >= '3'\n", ""
            )
        if self.error:
            return subprocess.CompletedProcess(command, 1, "", self.error)
        self.pins = Path(command[command.index("--constraint") + 1]).read_text(encoding="utf-8")
        target = Path(command[command.index("--target") + 1])
        package = target / "fake_rl_plugin"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(PLUGIN, encoding="utf-8")
        manifest = {
            "name": "modelwright-rl",
            "version": "9.9.9",
            "kinds": ["stage", "content", "environment"],
            "plugin_api": "2.0",
        }
        (package / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
        info = target / "modelwright_rl-9.9.9.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: modelwright-rl\nVersion: 9.9.9\n", encoding="utf-8"
        )
        (info / "entry_points.txt").write_text("[modelwright.plugins]\nrl = fake_rl_plugin\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")


@pytest.fixture
def uv(monkeypatch: pytest.MonkeyPatch) -> FakeUv:
    fake = FakeUv()
    monkeypatch.setattr(installing.subprocess, "run", fake)
    monkeypatch.setattr(installing.shutil, "which", lambda name: f"/usr/bin/{name}")
    return fake


def _registry(tmp_path: Path, **options: bool) -> PluginRegistry:
    from importlib.metadata import distributions

    packages = tmp_path / "plugin_packages"

    def points() -> list[object]:  # only what this test installed, whatever the environment holds
        folders = [str(f) for f in packages.glob("[a-z]*") if str(f) in sys.path]
        return [e for d in distributions(path=folders) for e in d.entry_points]

    return PluginRegistry(
        tmp_path / "plugins", installer=PluginInstaller(packages, **options), entry_point_source=points
    )  # type: ignore[arg-type]


def _client(registry: PluginRegistry, monkeypatch: pytest.MonkeyPatch, role: str = "admin") -> TestClient:
    monkeypatch.setattr(routes, "get_plugin_registry", lambda: registry)
    app = FastAPI()

    @app.middleware("http")
    async def caller(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.principal = Principal(subject="u1", name="Asha", role=role, via="test", user_id="u1")
        return await call_next(request)

    app.include_router(routes.router)
    return TestClient(app)


def _listed(client: TestClient, name: str) -> dict[str, object]:
    return next(p for p in client.get("/plugins/available").json() if p["name"] == name)


def test_an_admin_installs_a_plugin_and_it_loads_without_a_restart(
    tmp_path: Path, uv: FakeUv, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = _registry(tmp_path)
    registry.startup()
    client = _client(registry, monkeypatch)
    before = _listed(client, "rl")
    assert (before["installed"], before["can_install"], before["install_state"]) == (False, True, "idle")
    started = client.post("/plugins/available/rl/install")
    assert started.status_code == 202 and started.json()["install_state"] == "installing"
    after = _listed(client, "rl")  # the test client runs the background task before it returns
    assert (after["installed"], after["install_state"]) == (True, "installed"), after
    [plugin] = client.get("/plugins").json()["items"]
    assert (
        plugin["id"] == "modelwright-rl" and plugin["status"] == "loaded" and plugin["installed_by"]["name"] == "Asha"
    )
    assert client.post("/plugins/available/rl/install").status_code == 409  # it is there already

    assert uv.pins == "numpy==2.3.1\npolars==1.9.0 ; python_version >= '3'"
    [_, install] = uv.commands
    assert install[-1].endswith("plugins/modelwright-rl") and install[:3] == ["uv", "pip", "install"]
    assert "--no-editable" in install  # a plugin it requires is copied, not linked
    folder = str(tmp_path / "plugin_packages" / "rl")
    assert sys.path[-1] == folder and os.environ["PYTHONPATH"].endswith(folder)  # last: platform packages win
    assert [p.name for p in (tmp_path / "plugin_packages").iterdir()] == ["rl"]  # nothing half-made is left


def test_an_installed_plugin_is_found_after_a_restart_and_by_a_running_worker(
    tmp_path: Path, uv: FakeUv, monkeypatch: pytest.MonkeyPatch
) -> None:
    import backend.core.features.plugins as plugins

    worker = _registry(tmp_path)
    monkeypatch.setattr(plugins, "_registry", worker)
    plugins.ensure_plugins_loaded()
    assert worker.records() == []
    PluginInstaller(tmp_path / "plugin_packages").install(FIRST_PARTY[3])  # by the API, another process
    sys.path.pop()
    plugins.ensure_plugins_loaded()
    assert [r.status for r, _ in worker.records()] == ["loaded"]

    sys.path.pop()
    restarted = _registry(tmp_path)
    restarted.startup()
    assert [r.plugin_id for r, _ in restarted.records()] == ["modelwright-rl"]


def test_a_failed_installation_is_told_and_leaves_the_earlier_copy(
    tmp_path: Path, uv: FakeUv, monkeypatch: pytest.MonkeyPatch
) -> None:
    earlier = tmp_path / "plugin_packages" / "sciml"
    earlier.mkdir(parents=True)
    (earlier / "kept.txt").write_text("kept", encoding="utf-8")
    uv.error = "no route to the package index"
    client = _client(_registry(tmp_path), monkeypatch)
    assert client.post("/plugins/available/sciml/install").status_code == 202
    failed = _listed(client, "sciml")
    assert failed["install_state"] == "failed" and failed["install_message"] == "no route to the package index"
    assert (earlier / "kept.txt").is_file() and [p.name for p in earlier.parent.iterdir()] == ["sciml"]
    assert client.post("/plugins/available/sciml/install").status_code == 202  # it can be tried again


@pytest.mark.parametrize("name", ["requests", "modelwright-rl", "..%2Frl", "rl==1.0", "git+https:%2F%2Fexample.org"])
def test_only_the_platform_s_own_plugins_can_be_named(
    tmp_path: Path, uv: FakeUv, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    assert _client(_registry(tmp_path), monkeypatch).post(f"/plugins/available/{name}/install").status_code == 404
    assert uv.commands == []


def test_only_admins_install(tmp_path: Path, uv: FakeUv, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _client(_registry(tmp_path), monkeypatch, "editor").post("/plugins/available/rl/install").status_code == 403
    assert uv.commands == []


def test_a_server_that_cannot_install_says_why(tmp_path: Path, uv: FakeUv, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(_registry(tmp_path, enabled=False), monkeypatch)
    listed = _listed(client, "rl")
    assert listed["can_install"] is False and "PLUGINS_INSTALL" in str(listed["cannot_install_reason"])
    assert client.post("/plugins/available/rl/install").status_code == 409
    rl = first_party("rl")
    assert rl is not None
    bare = PluginInstaller(tmp_path / "p", sources=tmp_path / "none")
    assert "without the plugins' source" in bare.why_not(rl)
    monkeypatch.setattr(installing.shutil, "which", lambda name: None)
    assert "no uv" in PluginInstaller(tmp_path / "p").why_not(rl)
    with pytest.raises(PluginInstallError):
        PluginInstaller(tmp_path / "p").begin(rl)


def test_folders_with_other_names_are_never_imported(tmp_path: Path) -> None:
    (tmp_path / "planted").mkdir()
    (tmp_path / "polars").mkdir()
    installer = PluginInstaller(tmp_path)
    assert installer.use_installed() is True and installer.use_installed() is False
    assert str(tmp_path / "polars") in sys.path and str(tmp_path / "planted") not in sys.path


def test_the_plugins_screen_can_show_every_kind_a_manifest_may_name() -> None:
    kinds = set(get_args(PluginKindId))
    assert kinds == set(get_args(ShownKindId)) == set(routes.KIND_LABELS)
    for plugin in FIRST_PARTY:
        for manifest in (PLUGIN_SOURCES / f"modelwright-{plugin.name}").rglob("plugin.json"):
            assert set(PluginManifest.model_validate_json(manifest.read_text(encoding="utf-8")).kinds) <= kinds


def test_another_plugin_with_a_similar_name_does_not_count_as_installed() -> None:
    rl = first_party("rl")
    assert rl is not None
    assert not is_installed(rl, {"acme-url", "acme_rl"})
    assert is_installed(rl, {"modelwright-rl"}) and is_installed(rl, {"modelwright_rl"})


def test_a_plugin_that_is_not_loaded_lists_what_it_is_known_to_add(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    listed = _client(_registry(tmp_path), monkeypatch).get("/plugins/available").json()
    graph = next(p for p in listed if p["name"] == "graph")
    assert {"label": "Data types", "items": ["Graph"]} in graph["adds"]
    labels = {a["label"] for p in listed for a in p["adds"]}
    assert not [label for label in labels if "_" in label], "a kind without a name for people"


def test_an_uninstalled_plugin_is_deleted_and_can_be_installed_again(
    tmp_path: Path, uv: FakeUv, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = _registry(tmp_path)
    registry.startup()
    client = _client(registry, monkeypatch)
    client.post("/plugins/available/rl/install")
    folder = tmp_path / "plugin_packages" / "rl"
    assert folder.is_dir() and str(folder) in sys.path
    assert _client(registry, monkeypatch, role="editor").delete("/plugins/modelwright-rl").status_code == 403
    client = _client(registry, monkeypatch)
    assert client.delete("/plugins/modelwright-rl").status_code == 204
    assert not folder.exists() and str(folder) not in sys.path and str(folder) not in os.environ["PYTHONPATH"]
    assert client.get("/plugins").json()["items"] == []
    assert client.delete("/plugins/modelwright-rl").status_code == 404
    listed = _listed(client, "rl")
    assert (listed["installed"], listed["can_install"], listed["install_state"]) == (False, True, "idle")
    client.post("/plugins/available/rl/install")
    assert folder.is_dir() and [p["status"] for p in client.get("/plugins").json()["items"]] == ["loaded"]


def test_a_plugin_of_the_servers_image_stays_uninstalled_and_comes_back_without_a_download(
    tmp_path: Path, uv: FakeUv, monkeypatch: pytest.MonkeyPatch
) -> None:
    from importlib.metadata import distributions

    image = tmp_path / "image"
    uv(["uv", "pip", "--constraint", os.devnull, "--target", str(image)])
    monkeypatch.syspath_prepend(str(image))

    def server() -> PluginRegistry:
        found = PluginRegistry(
            tmp_path / "plugins",
            installer=PluginInstaller(tmp_path / "plugin_packages"),
            entry_point_source=lambda: [e for d in distributions(path=[str(image)]) for e in d.entry_points],
        )
        found.startup()
        return found

    client = _client(server(), monkeypatch)
    assert client.delete("/plugins/modelwright-rl").status_code == 204
    assert (image / "fake_rl_plugin").is_dir()  # the operator's files
    registry = server()  # a restart, or a worker
    client = _client(registry, monkeypatch)
    assert client.get("/plugins").json()["items"] == []
    uv.commands.clear()
    monkeypatch.setattr(installing.shutil, "which", lambda name: None)  # not even uv is needed
    assert _listed(client, "rl")["can_install"] is True
    assert client.post("/plugins/available/rl/install").status_code == 202
    assert uv.commands == [] and [p["status"] for p in client.get("/plugins").json()["items"]] == ["loaded"]
    client.delete("/plugins/modelwright-rl")
    assert client.post("/plugins", json={"source": "modelwright-rl"}).json()["id"] == "modelwright-rl"


def test_changes_of_plugins_are_audited() -> None:
    from backend.core.tenancy.audit.events import RULES

    def action(method: str, path: str) -> str | None:
        return next((r.action for r in RULES if r.method == method and r.pattern.match(path)), None)

    assert action("POST", "/plugins/available/rl/install") == "plugin_installed"
    assert action("PATCH", "/plugins/modelwright-rl") == "plugin_changed"
    assert action("DELETE", "/plugins/modelwright-rl") == "plugin_uninstalled"
    assert action("POST", "/plugins/modelwright-rl/update") == "plugin_changed"


def test_a_plugin_carried_in_the_folder_of_an_uninstalled_one_goes_with_it(
    tmp_path: Path, uv: FakeUv, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = _registry(tmp_path)
    registry.startup()
    client = _client(registry, monkeypatch)
    client.post("/plugins/available/rl/install")
    # The rl package lies in the folder of the plugin audio, as a plugin audio requires would.
    (tmp_path / "plugin_packages" / "rl").rename(tmp_path / "plugin_packages" / "audio")
    audio = tmp_path / "plugin_packages" / "audio"
    (audio / "fake_audio_plugin").mkdir()
    (audio / "fake_audio_plugin" / "__init__.py").write_text(PLUGIN, encoding="utf-8")
    manifest = {"name": "modelwright-audio", "version": "1.0.0", "kinds": ["stage"], "requires": ["modelwright-rl"]}
    (audio / "fake_audio_plugin" / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    info = audio / "modelwright_audio-1.0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: modelwright-audio\nVersion: 1.0.0\n", encoding="utf-8")
    (info / "entry_points.txt").write_text("[modelwright.plugins]\naudio = fake_audio_plugin\n", encoding="utf-8")
    registry = _registry(tmp_path)
    registry.startup()
    client = _client(registry, monkeypatch)
    assert [p["status"] for p in client.get("/plugins").json()["items"]] == ["loaded", "loaded"]
    assert client.delete("/plugins/modelwright-rl").status_code == 409  # audio needs it
    assert client.delete("/plugins/modelwright-audio").status_code == 204
    assert not audio.exists() and client.get("/plugins").json()["items"] == []


@pytest.fixture
def sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Platform sources of the rl plugin that a test can change, and an uv that copies them, as the real one does."""
    root = tmp_path / "sources"
    package = root / "modelwright-rl" / "src" / "modelwright_rl"
    package.mkdir(parents=True)
    (root / "modelwright-rl" / "pyproject.toml").write_text("", encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "plugin.py").write_text(PLUGIN + "CODE = 'first'\n", encoding="utf-8")
    manifest = {"name": "modelwright-rl", "version": "0.1.0", "kinds": ["stage"], "plugin_api": "2.0"}
    (package / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")

    def run(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        if command[1] == "export":
            return subprocess.CompletedProcess(command, 0, "", "")
        if (root / "offline").exists():
            return subprocess.CompletedProcess(command, 1, "", "no route to the package index")
        target = Path(command[command.index("--target") + 1])
        shutil.copytree(package, target / "modelwright_rl", ignore=shutil.ignore_patterns("__pycache__"))
        info = target / "modelwright_rl-0.1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: modelwright-rl\nVersion: 0.1.0\n", encoding="utf-8"
        )
        (info / "entry_points.txt").write_text("[modelwright.plugins]\nrl = modelwright_rl.plugin\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(installing.subprocess, "run", run)
    monkeypatch.setattr(installing.shutil, "which", lambda name: f"/usr/bin/{name}")
    # An environment that has the real plugin (CI installs them all) would import it before the copy.
    sys.path[:] = [p for p in sys.path if not (Path(p) / "modelwright_rl").is_dir()]
    for name in [n for n in sys.modules if n.split(".")[0] == "modelwright_rl"]:
        monkeypatch.delitem(sys.modules, name)
    yield root
    for name in [n for n in sys.modules if n.split(".")[0] == "modelwright_rl"]:
        del sys.modules[name]  # the copy; monkeypatch then puts the real one back


def _with_sources(tmp_path: Path, sources: Path) -> PluginRegistry:
    registry = _registry(tmp_path)
    assert registry.installer is not None
    registry.installer.sources = sources
    registry.startup()
    return registry


def _running_code() -> str:
    return str(sys.modules["modelwright_rl.plugin"].CODE)


def _platform_update(sources: Path, code: str = "second") -> None:
    (sources / "modelwright-rl" / "src" / "modelwright_rl" / "plugin.py").write_text(
        PLUGIN + f"CODE = {code!r}\n", encoding="utf-8"
    )


def test_a_copy_older_than_the_platform_is_told_and_updated(
    tmp_path: Path, sources: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = _with_sources(tmp_path, sources)
    client = _client(registry, monkeypatch)
    client.post("/plugins/available/rl/install")
    [plugin] = client.get("/plugins").json()["items"]
    assert plugin["status"] == "loaded" and plugin["update"] is None
    assert client.post("/plugins/modelwright-rl/update").status_code == 409  # it is up to date

    _platform_update(sources)
    [plugin] = client.get("/plugins").json()["items"]
    assert plugin["update"] == {"state": "idle", "message": "", "blocked_reason": ""}
    editor = _client(registry, monkeypatch, role="editor")
    assert editor.post("/plugins/modelwright-rl/update").status_code == 403
    client = _client(registry, monkeypatch)
    started = client.post("/plugins/modelwright-rl/update")
    assert started.status_code == 202 and started.json()["update"]["state"] == "installing"
    [plugin] = client.get("/plugins").json()["items"]
    assert (plugin["status"], plugin["update"], _running_code()) == ("loaded", None, "second")
    assert client.post("/plugins/unknown/update").status_code == 404


def test_a_failed_update_keeps_the_old_copy_running(
    tmp_path: Path, sources: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(_with_sources(tmp_path, sources), monkeypatch)
    client.post("/plugins/available/rl/install")
    _platform_update(sources)
    (sources / "offline").touch()
    assert client.post("/plugins/modelwright-rl/update").status_code == 202
    [plugin] = client.get("/plugins").json()["items"]
    assert (plugin["status"], _running_code()) == ("loaded", "first")
    assert plugin["update"]["state"] == "failed" and "no route" in plugin["update"]["message"]
    (sources / "offline").unlink()
    client.post("/plugins/modelwright-rl/update")  # it can be tried again
    assert client.get("/plugins").json()["items"][0]["update"] is None


def test_an_update_leaves_a_plugin_that_was_switched_off_off(
    tmp_path: Path, sources: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(_with_sources(tmp_path, sources), monkeypatch)
    client.post("/plugins/available/rl/install")
    client.patch("/plugins/modelwright-rl", json={"enabled": False})
    _platform_update(sources)
    client.post("/plugins/modelwright-rl/update")
    [plugin] = client.get("/plugins").json()["items"]
    assert (plugin["enabled"], plugin["status"], plugin["update"]) == (False, "disabled", None)


def test_an_update_starts_a_plugin_whose_old_copy_no_longer_loads(
    tmp_path: Path, sources: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _platform_update(sources, "old")
    module = sources / "modelwright-rl" / "src" / "modelwright_rl" / "plugin.py"
    module.write_text("from backend.moved_away import gone\n" + module.read_text(encoding="utf-8"), encoding="utf-8")
    client = _client(_with_sources(tmp_path, sources), monkeypatch)
    client.post("/plugins/available/rl/install")
    assert client.get("/plugins").json()["items"][0]["status"] == "failed"
    _platform_update(sources)
    client.post("/plugins/modelwright-rl/update")
    [plugin] = client.get("/plugins").json()["items"]
    assert (plugin["status"], plugin["error"], _running_code()) == ("loaded", None, "second")


def test_a_running_worker_takes_the_updated_copy(
    tmp_path: Path, sources: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import backend.core.features.plugins as plugins

    api = PluginInstaller(tmp_path / "plugin_packages", sources=sources)  # another process
    rl = first_party("rl")
    assert rl is not None
    api.install(rl)
    worker = _with_sources(tmp_path, sources)
    monkeypatch.setattr(plugins, "_registry", worker)
    plugins.ensure_known()
    assert _running_code() == "first"
    _platform_update(sources)
    api.install(rl)
    plugins.ensure_known()
    assert _running_code() == "second" and [r.status for r, _ in worker.records()] == ["loaded"]


def test_a_plugin_of_the_servers_image_is_not_updated_from_the_screen(
    tmp_path: Path, uv: FakeUv, monkeypatch: pytest.MonkeyPatch
) -> None:
    from importlib.metadata import distributions

    image = tmp_path / "image"
    uv(["uv", "pip", "--constraint", os.devnull, "--target", str(image)])
    monkeypatch.syspath_prepend(str(image))
    registry = PluginRegistry(
        tmp_path / "plugins",
        installer=PluginInstaller(tmp_path / "plugin_packages"),
        entry_point_source=lambda: [e for d in distributions(path=[str(image)]) for e in d.entry_points],
    )
    registry.startup()
    client = _client(registry, monkeypatch)
    assert client.get("/plugins").json()["items"][0]["update"] is None
    refused = client.post("/plugins/modelwright-rl/update")
    assert refused.status_code == 409 and "updated with the server" in refused.json()["detail"]
