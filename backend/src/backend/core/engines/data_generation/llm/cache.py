"""Model answers cached on disk, so a preview repeated or a run started again with the same settings and seed does not
pay twice. One JSON file per request, named by the hash of everything that shapes the answer."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from backend.core.engines.data_generation.llm.base import Completion

logger = logging.getLogger(__name__)


def request_key(parts: dict[str, Any]) -> str:
    """The cache key of a request: backend, base URL, model, prompts, limits and the request's index in the run."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class ResponseCache:
    def __init__(self, folder: Path | None) -> None:
        self.folder = folder

    def _path(self, key: str) -> Path | None:
        return self.folder / key[:2] / f"{key}.json" if self.folder is not None else None

    def get(self, key: str) -> Completion | None:
        path = self._path(key)
        if path is None or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return Completion(text=str(data["text"]), stop_reason=data.get("stop_reason"))
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Ignoring an unreadable cached answer %s: %s", path.name, exc)
            return None

    def put(self, key: str, completion: Completion) -> None:
        path = self._path(key)
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                json.dump({"text": completion.text, "stop_reason": completion.stop_reason}, out)
            os.replace(tmp, path)  # atomic: parallel requests never see half a file
        except OSError as exc:
            logger.warning("Could not cache an answer in %s: %s", path.parent, exc)
