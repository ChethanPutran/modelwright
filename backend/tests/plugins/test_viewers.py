"""The core's viewers (D27 §6): what a plugin's views may hold, and the files they may show."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.core.pipeline.engine.viewers import VIEWERS, ViewerError, check_views, resolve_file, view_files

PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    out = tmp_path / "step"
    (out / "frames").mkdir(parents=True)
    for name in ("a.png", "frames/0.png", "frames/1.png"):
        (out / name).write_bytes(PNG)
    (out / "tone.wav").write_bytes(b"RIFF")
    (tmp_path / "secret.png").write_bytes(PNG)
    return out


def test_every_viewer_checks_its_data_and_lists_its_files(folder: Path) -> None:
    views: list[dict[str, Any]] = [
        {"viewer": "image_grid", "title": "Samples", "files": ["a.png"], "captions": ["first"]},
        {"viewer": "sounds", "title": "Tones", "files": ["tone.wav"]},
        {"viewer": "chart", "title": "Return", "series": [{"name": "return", "points": [[1, -2.0], [2, 0.5]]}]},
        {"viewer": "table", "title": "Scores", "columns": ["seed", "return"], "rows": [[0, 1.5], [1, None]]},
        {"viewer": "points", "title": "Scan", "points": [[0, 0, 0], [1, 2, 3]], "labels": ["floor", "wall"]},
        {
            "viewer": "episode",
            "title": "Episode",
            "steps": [{"frame": "frames/0.png", "action": "right", "reward": -0.1}, {"action": [0.5], "reward": 1}],
        },
    ]
    checked = check_views(views, folder)
    assert [v["viewer"] for v in checked] == ["image_grid", "sounds", "chart", "table", "points", "episode"]
    assert set(VIEWERS) >= {v["viewer"] for v in checked} | {"clips"}
    assert [view_files(v) for v in checked] == [["a.png"], ["tone.wav"], [], [], [], ["frames/0.png"]]
    assert resolve_file(folder, "frames/0.png") == (folder / "frames/0.png").resolve()


@pytest.mark.parametrize(
    ("view", "message"),
    [
        ({"viewer": "hologram", "title": "x"}, "not valid"),
        ({"viewer": "image_grid", "title": "x", "files": ["../secret.png"]}, "outside the step's output folder"),
        ({"viewer": "image_grid", "title": "x", "files": ["/etc/passwd"]}, "relative"),
        ({"viewer": "image_grid", "title": "x", "files": ["missing.png"]}, "did not write"),
        ({"viewer": "image_grid", "title": "x", "files": ["tone.wav"]}, "cannot show"),
        ({"viewer": "image_grid", "title": "x", "files": ["a.png"], "captions": []}, "0 captions for 1 files"),
        ({"viewer": "points", "title": "x", "points": [[0, 0, 0]], "labels": ["a", "b"]}, "2 labels for 1 points"),
        ({"viewer": "table", "title": "x", "columns": ["a"], "rows": [[1, 2]]}, "differs from its columns"),
        (
            {"viewer": "episode", "title": "x", "steps": [{"frame": "../secret.png", "action": 0, "reward": 0}]},
            "outside",
        ),
        ({"viewer": "chart", "title": "x", "series": [], "script": "alert(1)"}, "not valid"),
    ],
)
def test_a_view_that_cannot_be_shown_is_refused(folder: Path, view: dict[str, Any], message: str) -> None:
    with pytest.raises(ViewerError, match=message):
        check_views([view], folder)


def test_views_must_be_a_short_list(folder: Path) -> None:
    with pytest.raises(ViewerError, match="list"):
        check_views({"viewer": "table"}, folder)
    with pytest.raises(ViewerError, match="at most"):
        check_views([{"viewer": "image_grid", "title": "x", "files": ["a.png"]}] * 21, folder)
    with pytest.raises(ViewerError, match="not a picture"):
        resolve_file(folder, "notes.txt")
