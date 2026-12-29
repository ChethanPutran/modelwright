"""The first-party plugins in ``plugins/`` in tests: their sources on the import path (of this process and of the
Python workers Spark starts, as an install would give), and registered as the platform registers them."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from importlib import import_module
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from backend.core.engines.data_collection.sources import SCRAPER_CLASSES
from backend.core.engines.data_generation import GENERATOR_KINDS
from backend.core.engines.ml.backends import BACKENDS
from backend.core.engines.ml.modalities import MODALITIES
from backend.core.engines.ml.modalities.text.adapters import STRATEGIES
from backend.core.engines.ml.optimization.methods import OPTIMIZATIONS
from backend.core.engines.ml.serving.cloud.registry import CLOUD_TARGETS
from backend.core.engines.ml.serving.runtimes import SERVING_RUNTIMES
from backend.core.engines.ml.training.finetuning_methods import METHODS
from backend.core.engines.ml.training.programs import PROGRAMS
from backend.core.engines.model_studio.components import COMPONENTS
from backend.core.features.data_pipelines.steps import STEPS
from backend.core.features.data_sources.connectors import PLUGIN_HUBS
from backend.core.features.plugins.context import PluginContext, PluginError
from backend.core.features.plugins.manifest import MANIFEST_FILE
from backend.core.features.plugins.registry import PluginRegistry
from backend.core.pipeline.compute.agent.launchers import LAUNCHERS
from backend.core.pipeline.compute.cloud.registry import CLOUD_COMPUTE_TARGETS
from backend.core.platform.backends import EXECUTION_BACKENDS
from backend.core.platform.features import FEATURES
from backend.core.platform.first_party import provided
from backend.core.platform.trackers import TRACKERS

PLUGINS = Path(__file__).resolve().parents[2] / "plugins"


def use(package: str) -> None:
    """Make ``package`` (e.g. ``modelwright-spark``) and the plugins it requires importable here and in Spark's
    Python workers."""
    folder = PLUGINS / package / "src"
    manifest = folder / package.replace("-", "_") / MANIFEST_FILE
    for name in json.loads(manifest.read_text(encoding="utf-8")).get("requires", []) if manifest.is_file() else []:
        use(name)
    src = str(folder)
    if src not in sys.path:
        sys.path.insert(0, src)
    paths = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if src not in paths:
        os.environ["PYTHONPATH"] = os.pathsep.join([src, *paths])


@contextmanager
def registered(package: str) -> Iterator[ModuleType]:
    """The plugin registered with the kinds its manifest declares, after the
    plugins it requires, and removed afterwards; when the platform already
    loaded it (an installed plugin and an app start-up in this test process), it is left as it is."""
    use(package)
    plugin = import_module(f"{package.replace('-', '_')}.plugin")
    manifest = json.loads((Path(str(plugin.__file__)).parent / MANIFEST_FILE).read_text(encoding="utf-8"))
    context = PluginContext(package, manifest["kinds"])
    with ExitStack() as required:
        for name in manifest.get("requires", []):
            required.enter_context(registered(name))
        try:
            plugin.register(context)
        except PluginError as exc:
            context.rollback()
            if "already registered" not in str(exc):
                raise
        try:
            yield plugin
        finally:
            context.rollback()


@contextmanager
def without_plugin_entries(kind: str) -> Iterator[None]:
    """As on a server without the first-party plugins that provide entries of ``kind``, whatever was loaded before.

    Installed plugins do not load meanwhile: what they registered would be dropped at the end, while the registry
    counts them as loaded, and the tests after this one would miss them."""
    entries = {"optimization": OPTIMIZATIONS._entries, "modality": MODALITIES._entries, "component": COMPONENTS,
               "training_backend": BACKENDS._entries, "training_program": PROGRAMS._entries,
               "finetuning_method": METHODS._entries, "finetuning_strategy": STRATEGIES._entries, "data_step": STEPS, "scraper": SCRAPER_CLASSES, "connector": PLUGIN_HUBS, "feature": FEATURES, "generator": GENERATOR_KINDS, "deployment_target": CLOUD_TARGETS, "compute_provider": CLOUD_COMPUTE_TARGETS, "execution_backend": EXECUTION_BACKENDS, "compute_runtime": LAUNCHERS, "tracker": TRACKERS, "serving_runtime": SERVING_RUNTIMES}[kind]  # fmt: skip
    moved = {entry for entry, _, _ in provided(kind)}
    before = dict(entries)
    for key in before:
        if key.split("@", 1)[0] in moved:
            del entries[key]
    try:
        with patch.object(PluginRegistry, "startup", lambda self, *, persist=True: None):
            yield
    finally:
        entries.clear()
        entries.update(before)


def web_text_ready() -> bool:
    """The web-text plugin's packages are there (warcio, trafilatura, fastText)."""
    return all(importlib.util.find_spec(name) is not None for name in ("warcio", "trafilatura", "fasttext"))


def polars_ready() -> bool:
    return importlib.util.find_spec("polars") is not None


def spark_ready() -> bool:
    """PySpark and Java 17 or later are there (what the Spark plugin needs)."""
    if importlib.util.find_spec("pyspark") is None:
        return False
    java_home = os.environ.get("JAVA_HOME")
    return bool(java_home and (Path(java_home) / "bin" / "java").exists()) or shutil.which("java") is not None
