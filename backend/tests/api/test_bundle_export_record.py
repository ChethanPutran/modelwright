"""The export record of a bundle is replaced whole: a status poll never reads it half written (ISS-0515)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from backend.core.features.bundles import service
from backend.core.features.bundles.service import BundleExports
from backend.core.platform.config import settings

EXPORT_ID = "bx_0123456789ab"


def test_the_record_is_complete_at_every_moment_a_reader_could_look(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "RUNTIME_PATH", tmp_path)
    exports = BundleExports()
    first = {"id": EXPORT_ID, "project_id": "p1", "status": "building"}
    exports._save(first)
    seen: list[dict[str, Any]] = []
    real_replace = os.replace

    def replace(source: Path, target: Path) -> None:
        # The moment before the swap: the old record is still there whole, and the new one is whole beside it.
        seen.append(json.loads(Path(target).read_text()))
        seen.append(json.loads(Path(source).read_text()))
        real_replace(source, target)

    monkeypatch.setattr(service.os, "replace", replace)
    exports._save({**first, "status": "ready"})

    assert [r["status"] for r in seen] == ["building", "ready"]
    assert exports.get(EXPORT_ID, "p1")["status"] == "ready"
    assert [p.name for p in (tmp_path / "bundles" / EXPORT_ID).iterdir()] == ["export.json"]  # no temporary left
