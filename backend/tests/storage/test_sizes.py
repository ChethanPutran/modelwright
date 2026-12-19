"""``folder_size`` must not raise on folders this process cannot read (ISS-0260)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from backend.core.platform.storage.sizes import folder_size


def test_sizes_a_folder_and_a_file(tmp_path: Path) -> None:
    (tmp_path / "a.bin").write_bytes(b"12345")
    assert folder_size(tmp_path) == 5
    assert folder_size(tmp_path / "a.bin") == 5
    assert folder_size(tmp_path / "missing") is None


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read everything")
def test_unreadable_folder_does_not_raise(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "x").write_bytes(b"1")
    locked.chmod(0)
    try:
        assert folder_size(tmp_path) == 0
        assert folder_size(locked) == 0
    finally:
        locked.chmod(0o700)
