"""Every extra that a script, an image build or a workflow installs is one the backend defines (ISS-0654): the images are
built only after a merge, so a renamed or removed extra would otherwise be found on ``main``."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

from backend.core.platform.first_party import FIRST_PARTY

ROOT = Path(__file__).resolve().parents[3]
EXTRAS = set(
    tomllib.loads((ROOT / "backend" / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
)
INSTALLERS = (
    "scripts/start_backend.sh",
    "backend/docker/sync-options.sh",
    ".github/workflows/backend.yml",
    ".github/workflows/security.yml",
)
PLUGIN_LISTS = (
    (".github/workflows/publish.yml", r"plugins: ([\w -]+)$"),
    ("docker-compose.yml", r"\$\{PLUGINS-([\w -]+)\}"),
)


@pytest.mark.parametrize("path", INSTALLERS)
def test_the_installed_extras_exist(path: str) -> None:
    named = set(re.findall(r"--extra ([a-z][\w-]*)(?![\w$-])", (ROOT / path).read_text(encoding="utf-8"))) - {"plugin-"}
    assert named and named <= EXTRAS, f"{path} installs unknown extras: {sorted(named - EXTRAS)}"


@pytest.mark.parametrize(("path", "pattern"), PLUGIN_LISTS)
def test_the_plugins_of_the_images_have_an_extra(path: str, pattern: str) -> None:
    lists = re.findall(pattern, (ROOT / path).read_text(encoding="utf-8"), re.MULTILINE)
    assert lists
    for names in lists:
        missing = {name for name in names.split() if f"plugin-{name}" not in EXTRAS}
        assert not missing, f"{path} installs unknown plugins: {sorted(missing)}"


def test_the_start_script_installs_the_common_plugins() -> None:
    script = (ROOT / "scripts" / "start_backend.sh").read_text(encoding="utf-8")
    assert '--extra "${PLUGIN_EXTRA:-common}"' in script
    project = tomllib.loads((ROOT / "backend" / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    (common,) = project["optional-dependencies"]["common"]
    match = re.fullmatch(r"backend\[([\w,-]+)\]", common)
    assert match
    names = match[1].split(",")
    assert set(names) <= {plugin.extra for plugin in FIRST_PARTY}
