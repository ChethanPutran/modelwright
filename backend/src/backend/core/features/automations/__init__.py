"""Automations (d21 "Automations", ISS-0109), the part every install has: the tables with their store, what automations need
of the platform, the loop that calls them, and the interface of the service the routes use. The automations themselves
(triggers, conditions, actions, schedules, templates) are the plugin ``plugins/modelwright-automations`` (D27 §4.4),
registered as the feature ``automations``.

Automations and their runs stay in the database while the plugin is not installed, and nothing fires; what they name (a
pipeline, a dataset) is still protected from deletion. Modules: ``store`` (tables, persistence), ``platform`` (the
protocol), ``scheduler`` (the loop in the lifespan) and ``contract`` (the service's interface and errors).
"""

from backend.core.features.automations.contract import AUTOMATIONS, RUN_AS, AutomationError, AutomationService
from backend.core.features.automations.platform import Platform
from backend.core.features.automations.scheduler import run_scheduler, scheduler_pass
from backend.core.features.automations.store import (
    AutomationConflictError,
    AutomationNotFoundError,
    AutomationStore,
    get_automation_store,
    reset_automation_store,
)

__all__ = [
    "AUTOMATIONS",
    "RUN_AS",
    "AutomationConflictError",
    "AutomationError",
    "AutomationNotFoundError",
    "AutomationService",
    "AutomationStore",
    "Platform",
    "get_automation_store",
    "reset_automation_store",
    "run_scheduler",
    "scheduler_pass",
]
