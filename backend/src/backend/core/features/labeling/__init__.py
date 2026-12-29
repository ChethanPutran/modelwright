"""Labeling (d21 "Labeling", D22 §3.2), the part every install has: the tables, their store, and what the routes and jobs
need of the labeling tool. The tool itself (queues, agreement, export, suggestions, saving labels) is the plugin
``plugins/modelwright-labeling`` (D27 §4.2), registered as the feature ``labeling``.

Tasks stay in the database while the plugin is not installed, and a dataset a task reads is still protected from
deletion. Modules: ``models`` (tables, errors), ``store`` (persistence) and ``contract`` (the service's interface).
"""

from backend.core.features.labeling.contract import LABELING, LabelingService
from backend.core.features.labeling.models import LabelingError, LabelingForbiddenError, LabelingNotFoundError
from backend.core.features.labeling.store import LabelingStore, get_labeling_store, reset_labeling_store

__all__ = [
    "LABELING",
    "LabelingError",
    "LabelingForbiddenError",
    "LabelingNotFoundError",
    "LabelingService",
    "LabelingStore",
    "get_labeling_store",
    "reset_labeling_store",
]
