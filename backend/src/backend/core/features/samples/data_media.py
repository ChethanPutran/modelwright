"""Parts of the generated picture and clip datasets, here and in the plugins: colours, the archive and its manifest."""

from __future__ import annotations

import io
import json
import zipfile

COLOURS = {"red": (220, 50, 47), "green": (60, 170, 80), "blue": (50, 110, 220), "yellow": (240, 200, 60)}


def _archive(name: str, files: dict[str, bytes]) -> tuple[str, bytes]:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, content in files.items():
            # A fixed entry date keeps the archive the same for the same seed
            archive.writestr(zipfile.ZipInfo(path), content, zipfile.ZIP_DEFLATED)
    return name, buffer.getvalue()


def _manifest(rows: list[dict[str, str]]) -> bytes:
    return ("\n".join(json.dumps(row) for row in rows) + "\n").encode()
