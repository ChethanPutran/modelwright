"""Where the settings file and the runtime folder are: in a checkout, and for a worker installed as a package."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from backend.core.platform.config import Settings, home_dir

CODE = Path(__file__).resolve().parents[2] / "src" / "backend"
SHOW = "from backend.core.platform.config import settings; print(settings.RUNTIME_PATH, settings.S3_BUCKET)"


def test_a_checkout_keeps_its_folders() -> None:
    assert home_dir(CODE / "core/platform/config.py", {}) is None
    assert Settings.ENV_FILE == CODE.parents[1] / ".env"
    assert Settings.REPO_ROOT == CODE.parents[2]


def test_mw_home_names_the_folder(tmp_path: Path) -> None:
    assert home_dir(CODE / "core/platform/config.py", {"MW_HOME": str(tmp_path)}) == tmp_path


def test_an_installed_worker_reads_and_writes_in_its_home_not_its_environment(tmp_path: Path) -> None:
    """ISS-0661: it read .env from inside the virtual environment and wrote its runs there."""
    packages = tmp_path / "venv/lib/python3.12/site-packages"
    for part in ("__init__.py", "core/__init__.py", "core/platform"):
        source, target = CODE / part, packages / "backend" / part
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target)
        elif source.exists():
            shutil.copy(source, target)
    user = tmp_path / "user"
    (user / ".modelwright").mkdir(parents=True)
    (user / ".modelwright/.env").write_text("S3_BUCKET=from-home\n", encoding="utf-8")
    env = {"PATH": os.defpath, "HOME": str(user), "PYTHONPATH": str(packages)}

    def show(**extra: str) -> str:
        done = subprocess.run(
            [sys.executable, "-c", SHOW], env=env | extra, cwd=tmp_path, capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    assert show() == f"{user}/.modelwright/var from-home"
    assert show(MW_HOME=str(tmp_path / "other")) == f"{tmp_path}/other/var modelwright"
    assert not (tmp_path / "venv/lib/var").exists()
