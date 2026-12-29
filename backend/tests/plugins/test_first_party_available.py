"""GET /plugins/available: the first-party plugins, installed or not, with how to install them."""

from __future__ import annotations

from pathlib import Path

from backend.core.platform.first_party import FIRST_PARTY, is_installed


def test_every_first_party_plugin_has_install_commands() -> None:
    assert {p.name for p in FIRST_PARTY} == {"polars", "spark", "web-text", "rl", "robotics", "sciml", "onnx", "graph", "3d", "timeseries", "audio", "video", "vision", "generative", "llm", "scrapers", "hubs", "labeling", "datagen", "cloud", "distributed", "mlflow", "serving-pro", "boosting", "federated", "classroom", "assistant", "automations"}
    for p in FIRST_PARTY:
        assert f"--extra {p.extra}" in p.install
        assert f'PLUGINS="{p.name}"' in p.docker


def test_the_list_has_every_plugin_in_the_repository() -> None:
    folder = Path(__file__).resolve().parents[3] / "plugins"
    shipped = {p.parent.name.removeprefix("modelwright-") for p in folder.glob("modelwright-*/pyproject.toml")}
    assert {p.name for p in FIRST_PARTY} == shipped


def test_an_installed_plugin_is_recognised_by_its_id_or_source() -> None:
    polars = next(p for p in FIRST_PARTY if p.name == "polars")
    assert is_installed(polars, {"modelwright-polars"})
    assert is_installed(polars, {"polars"})
    assert not is_installed(polars, {"modelwright-spark"})
    web = next(p for p in FIRST_PARTY if p.name == "web-text")
    assert is_installed(web, {"modelwright-web-text"}) and not is_installed(web, {"modelwright-polars"})
