"""A built model server, started in the test process from its build context."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path
from typing import Any

# What a build context puts beside server.py: each server gets its own, with fresh counters.
IMAGE_MODULES = ("served", "serving_app", "server_metrics")


def load_model_server(context: Path) -> Any:
    """The ``app`` of ``context``'s ``server.py``, set up by the environment as the container's would be."""
    for name in IMAGE_MODULES:
        sys.modules.pop(name, None)
    sys.path.insert(0, str(context))
    try:
        return runpy.run_path(str(context / "server.py"))["app"]
    finally:
        sys.path.remove(str(context))
        for name in IMAGE_MODULES:
            sys.modules.pop(name, None)
