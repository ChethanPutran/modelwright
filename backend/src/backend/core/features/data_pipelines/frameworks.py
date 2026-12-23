"""The frameworks a data pipeline's table steps can run on (the document's ``framework``), as a registry.

``python`` is the built-in row engine and runs every step. ``pandas`` is built in too: it runs the table steps that
have a pandas version (``StepDef.run_pandas``) on a DataFrame. Other frameworks come from plugins (kind
``data_framework``: ``modelwright-polars``, ``modelwright-spark``), which register a ``DataFramework`` here; without
the plugin such a framework is unknown. Image steps and sources always use the row engine (ISS-0358, ISS-0554).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from backend.core.features.data_pipelines import runners
from backend.core.features.data_pipelines.codegen.pandas import PANDAS
from backend.core.features.data_pipelines.codegen.python import PYTHON
from backend.core.features.data_pipelines.codegen.writer import CodeWriter
from backend.core.features.data_pipelines.steps.base import StepDef, opt

DEFAULT_FRAMEWORK = "python"


@dataclass(frozen=True)
class DataFramework:
    """A framework: its id and label, which steps it has a version of, and how it runs one (None: the row engine).

    ``finish`` runs when a graph run on the framework ends, to free what its runner holds (a Spark session).
    ``code`` writes the pipeline as a script for the framework (the editor's Code view); None: no Code view.
    """

    value: str
    label: str
    supports: Callable[[StepDef], bool]
    runner: runners.Runner | None = None
    finish: Callable[[], None] | None = None
    code: CodeWriter | None = None
    fusable: Callable[[StepDef], bool] | None = None
    run_chain: runners.ChainRunner | None = None

    def fuses(self, step: StepDef) -> bool:
        return self.run_chain is not None and self.fusable is not None and self.fusable(step)


FRAMEWORKS: dict[str, DataFramework] = {
    framework.value: framework
    for framework in (
        DataFramework("python", "Python (built in)", supports=lambda step: True, code=PYTHON),
        DataFramework("pandas", "pandas", lambda step: step.run_pandas is not None, runners.run_pandas, code=PANDAS),
    )
}


def register_framework(framework: DataFramework) -> Callable[[], None]:
    """Add a framework (a plugin's); returns the undo. A taken id is refused."""
    if framework.value in FRAMEWORKS:
        raise ValueError(f"data-pipeline framework {framework.value!r} is already registered")
    FRAMEWORKS[framework.value] = framework

    def undo() -> None:
        FRAMEWORKS.pop(framework.value, None)

    return undo


def get_framework(name: str) -> DataFramework | None:
    return FRAMEWORKS.get(name)


def framework_options() -> list[dict[str, Any]]:
    """``GET /data-pipelines/frameworks``: the built-in frameworks and those plugins added."""
    return [
        {**opt(framework.value, framework.label), "fuses": framework.run_chain is not None}
        for framework in FRAMEWORKS.values()
    ]


def frameworks_for(step: StepDef) -> list[str]:
    """The frameworks that have a version of ``step`` (``python`` always)."""
    return [framework.value for framework in FRAMEWORKS.values() if framework.supports(step)]


def framework_of(document: dict[str, Any]) -> str:
    return str(document.get("framework") or DEFAULT_FRAMEWORK)


def check_framework(document: dict[str, Any]) -> str | None:
    """An error message when the document names a framework that is not registered here."""
    name = framework_of(document)
    if name in FRAMEWORKS:
        return None
    return (
        f"Unknown framework {name!r}; use one of {', '.join(sorted(FRAMEWORKS))} "
        "(other frameworks, such as Polars and Spark, come with a plugin)"
    )
