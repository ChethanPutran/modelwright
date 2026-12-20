"""The frameworks a data pipeline's table steps can run on (the document's ``framework``).

``python`` is the built-in row engine and runs every step. ``pandas`` runs the table steps that have a pandas
implementation (``StepDef.run_pandas``) on a DataFrame; image steps and sources always use the row engine. ``spark`` is
listed as coming soon until PySpark is a dependency.
"""

from __future__ import annotations

from typing import Any

from backend.core.features.data_pipelines.steps.base import COMING_SOON, opt

DEFAULT_FRAMEWORK = "python"
FRAMEWORKS: list[dict[str, Any]] = [
    opt("python", "Python (built in)"),
    opt("pandas", "pandas"),
    opt("spark", "Apache Spark", COMING_SOON),
]
_AVAILABLE = {f["value"] for f in FRAMEWORKS if not f.get("disabled")}


def framework_of(document: dict[str, Any]) -> str:
    return str(document.get("framework") or DEFAULT_FRAMEWORK)


def check_framework(document: dict[str, Any]) -> str | None:
    """An error message when the document names a framework that is unknown or not available yet."""
    name = framework_of(document)
    if name in _AVAILABLE:
        return None
    known = {f["value"]: f for f in FRAMEWORKS}
    if name in known:
        return f"{known[name]['label']} cannot be used yet ({known[name].get('note')})"
    return f"Unknown framework {name!r}; use one of {', '.join(sorted(known))}"
