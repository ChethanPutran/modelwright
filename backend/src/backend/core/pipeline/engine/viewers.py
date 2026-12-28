"""The fixed set of viewers a plugin's results are shown with (D27 §6).

Plugins ship no JavaScript: code from a plugin running in the browser could read every page and act as the user. A
plugin's stage instead returns ``views``, each naming one of these viewers and holding its data; the Runs screen draws
them. Files a view shows (pictures, clips, sounds, episode frames) are paths relative to the step's output folder,
checked here to lie inside it, so the API serves only files the step wrote. A new viewer is added here, and to
``frontend/src/pages/Runs/RunsView/RunViews.jsx``, when a plugin needs it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

MAX_VIEWS = 20
MAX_FILES = 64
MAX_CHART_POINTS = 5000
MAX_TABLE_ROWS = 500
MAX_POINTS = 20000
MAX_EPISODE_STEPS = 2000

PICTURE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})
CLIP_SUFFIXES = frozenset({".gif", ".webp", ".mp4", ".webm"})
SOUND_SUFFIXES = frozenset({".wav", ".mp3", ".ogg", ".flac"})
MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
}

Cell = str | int | float | bool | None


class ViewerError(ValueError):
    """A plugin returned a view no viewer can show, or one whose files lie outside its step's folder."""


class _View(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=120)


class ImageGridView(_View):
    viewer: Literal["image_grid"] = "image_grid"
    files: list[str] = Field(min_length=1, max_length=MAX_FILES)
    captions: list[str] | None = None


class ClipsView(_View):
    viewer: Literal["clips"] = "clips"
    files: list[str] = Field(min_length=1, max_length=16)
    captions: list[str] | None = None


class SoundsView(_View):
    viewer: Literal["sounds"] = "sounds"
    files: list[str] = Field(min_length=1, max_length=16)
    captions: list[str] | None = None


class ChartSeries(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=60)
    points: list[tuple[float, float]] = Field(min_length=1, max_length=MAX_CHART_POINTS)


class ChartView(_View):
    viewer: Literal["chart"] = "chart"
    x_label: str = ""
    y_label: str = ""
    series: list[ChartSeries] = Field(min_length=1, max_length=8)


class TableView(_View):
    viewer: Literal["table"] = "table"
    columns: list[str] = Field(min_length=1, max_length=50)
    rows: list[list[Cell]] = Field(max_length=MAX_TABLE_ROWS)


class PointsView(_View):
    """A 3D point cloud, drawn as a view the user can turn."""

    viewer: Literal["points"] = "points"
    points: list[tuple[float, float, float]] = Field(min_length=1, max_length=MAX_POINTS)
    labels: list[str] | None = None  # one per point, coloured by label


class EpisodeStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame: str | None = None  # a picture of the environment at this step
    action: str | float | list[float]
    reward: float


class EpisodeView(_View):
    """An episode replay: the frames with each step's action and reward."""

    viewer: Literal["episode"] = "episode"
    steps: list[EpisodeStep] = Field(min_length=1, max_length=MAX_EPISODE_STEPS)


View = Annotated[
    ImageGridView | ClipsView | SoundsView | ChartView | TableView | PointsView | EpisodeView,
    Field(discriminator="viewer"),
]
VIEWERS: dict[str, str] = {
    "image_grid": "Grid of pictures",
    "clips": "Looping clips",
    "sounds": "Sound players",
    "chart": "Chart",
    "table": "Table",
    "points": "3D points",
    "episode": "Episode replay",
}
_VIEWS = TypeAdapter(list[View])
_SUFFIXES = {"image_grid": PICTURE_SUFFIXES, "clips": CLIP_SUFFIXES, "sounds": SOUND_SUFFIXES}


def view_files(view: dict[str, Any]) -> list[str]:
    """The files a checked view shows, relative to its step's folder."""
    if view.get("viewer") == "episode":
        return [s["frame"] for s in view.get("steps") or [] if s.get("frame")]
    return list(view.get("files") or [])


def _inside(folder: Path, relative: str) -> Path:
    if not relative or Path(relative).is_absolute():
        raise ViewerError(f"view file {relative!r} must be a path relative to the step's output folder")
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ViewerError(f"view file {relative!r} lies outside the step's output folder")
    return path


def resolve_file(folder: Path, relative: str) -> Path:
    """The file ``relative`` of a step's views, inside its ``folder``; ViewerError otherwise."""
    path = _inside(folder, relative)
    if path.suffix.lower() not in MEDIA_TYPES:
        raise ViewerError(f"view file {relative!r} is not a picture, clip or sound")
    return path


def check_views(raw: Any, folder: Path) -> list[dict[str, Any]]:
    """The views a stage returned, validated, with their files checked to exist inside ``folder``."""
    if not isinstance(raw, list) or len(raw) > MAX_VIEWS:
        raise ViewerError(f"views must be a list of at most {MAX_VIEWS} views")
    try:
        views = [v.model_dump(mode="json") for v in _VIEWS.validate_python(raw)]
    except ValidationError as exc:
        raise ViewerError(f"views are not valid: {exc.errors()[0]['msg']} at {exc.errors()[0]['loc']}") from exc
    for view in views:
        allowed = _SUFFIXES.get(view["viewer"], PICTURE_SUFFIXES)
        captions = view.get("captions")
        if captions is not None and len(captions) != len(view.get("files") or []):
            raise ViewerError(f"view {view['title']!r} has {len(captions)} captions for {len(view['files'])} files")
        labels = view.get("labels")
        if labels is not None and len(labels) != len(view.get("points") or []):
            raise ViewerError(f"view {view['title']!r} has {len(labels)} labels for {len(view['points'])} points")
        if view["viewer"] == "table" and any(len(row) != len(view["columns"]) for row in view["rows"]):
            raise ViewerError(f"view {view['title']!r} has a row whose length differs from its columns")
        for relative in view_files(view):
            path = _inside(folder, relative)
            if path.suffix.lower() not in allowed:
                raise ViewerError(f"view {view['title']!r} cannot show {relative!r} ({view['viewer']})")
            if not path.is_file():
                raise ViewerError(f"view {view['title']!r} shows {relative!r}, which the step did not write")
    return views
