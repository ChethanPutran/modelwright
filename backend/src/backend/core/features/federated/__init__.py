"""Federated learning (d21 Federated), the part every install has: the tables (Alembic revision 0032), their store, the
settings with their limits, and what the routes need of the feature. The simulated sites and the job runner are the
plugin ``plugins/modelwright-federated`` (D27 §4.4), registered as the feature ``federated``.

Jobs and their rounds stay in the database while the plugin is not installed. Modules: ``store`` (tables, persistence),
``config`` (defaults and limits) and ``contract`` (the service's interface and errors).
"""

from backend.core.features.federated.contract import (
    FEDERATED,
    FederatedConflictError,
    FederatedError,
    FederatedService,
)
from backend.core.features.federated.store import (
    FederatedJobNotFoundError,
    FederatedStore,
    get_federated_store,
    reset_federated_store,
)

__all__ = [
    "FEDERATED",
    "FederatedConflictError",
    "FederatedError",
    "FederatedJobNotFoundError",
    "FederatedService",
    "FederatedStore",
    "get_federated_store",
    "reset_federated_store",
]
