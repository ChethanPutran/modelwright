"""Experiments: several model graphs trained with the same data, settings and seeds, and compared fairly (d21
"Experiments").

An experiment is one run per arm (a graph revision with optional setting overrides) and seed. Every run is evaluated on
the same rows (``data_seed``), so the arms are compared seed by seed. ``plan`` checks a request and works out each
arm's size and compute, ``store`` keeps experiments and runs (migration 0036), ``runner`` drives one experiment,
``stats`` and ``views`` turn its runs into means, intervals and differences, ``service`` is what the routes call and
``ports`` declares what it needs from the datasets, the model graphs and the orchestrator.
"""

from backend.core.features.experiments.models import ExperimentError, ExperimentNotFoundError, ExperimentStateError
from backend.core.features.experiments.service import ExperimentService
from backend.core.features.experiments.store import ExperimentStore, get_experiment_store, reset_experiment_store

__all__ = [
    "ExperimentError",
    "ExperimentNotFoundError",
    "ExperimentService",
    "ExperimentStateError",
    "ExperimentStore",
    "get_experiment_store",
    "reset_experiment_store",
]
