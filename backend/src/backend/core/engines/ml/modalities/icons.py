"""The icon each kind of data is drawn with: names of the drawings in ``frontend/src/components/ui/designIcons``."""

from __future__ import annotations

# Both spellings in use: the modality registry's ids and the ones the template galleries filter by.
MODALITY_ICONS: dict[str, str] = {
    "image": "imageFrame",
    "vision": "imageFrame",
    "text": "textLines",
    "tabular": "tableGrid",
    "time_series": "monitoring",
    "timeseries": "monitoring",
    "audio": "waveform",
    "video": "film",
    "image_text": "caption",
    "video_text": "film",
    "graph": "graphNet",
}
DEFAULT_ICON = "templates"


def modality_icon(modality: str | None) -> str:
    """The icon of a kind of data; a general one for a modality without its own, or for any modality (None)."""
    return MODALITY_ICONS.get(modality or "", DEFAULT_ICON)


__all__ = ["DEFAULT_ICON", "MODALITY_ICONS", "modality_icon"]
