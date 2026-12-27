"""Every icon a catalog names has a drawing in the frontend, so no component, stage, step or template shows a gap."""

import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from backend.core.engines.model_studio.components import DEFAULT_ICON, catalog, icon_of
from backend.core.engines.model_studio.templates import listed
from backend.core.features.data_pipelines.steps import step_catalog
from backend.core.pipeline.engine.stage_catalog import stage_catalog, stage_palette
from backend.core.pipeline.engine.templates import gallery

ICON_FILES = Path(__file__).parents[3] / "frontend/src/components/ui/designIcons"


def _named() -> Iterator[tuple[str, str | None]]:
    for component in catalog()["components"]:
        yield component["id"], component["ui"]["icon"]
    for category in catalog()["categories"]:
        yield category["id"], category.get("icon")
    for stage in stage_catalog():
        yield stage["id"], stage["icon"]
    for row in (row for group in stage_palette() for row in group["items"]):
        yield row["label"], row["icon"]
    for step in step_catalog():
        yield str(step["id"]), str(step["icon"])
    for model in listed():
        yield model.id, model.icon
    for template in gallery().templates:
        yield template.id, template.icon


def test_every_named_icon_is_drawn() -> None:
    if not ICON_FILES.is_dir():
        pytest.skip("the frontend is not part of this checkout")
    drawn = {
        name for file in ICON_FILES.glob("*.js") for name in re.findall(r"^\s+(\w+): '[Mm]", file.read_text(), re.M)
    }
    missing = {(owner, icon) for owner, icon in _named() if icon not in drawn}
    assert not missing


def test_a_category_without_an_icon_gets_the_general_one() -> None:
    assert icon_of("a-plugins-category") == DEFAULT_ICON
    assert icon_of("cnn") == "convolution"
