"""Federated learning jobs (d21 Federated): a server and simulated sites trained in-process, with persisted rounds.

- ``store``: the tables (Alembic revision 0032);
- ``service``: create, settings, pause/resume/stop and the job runner (rounds in a worker thread).

The simulation itself is ``core/engines/ml/federated``.
"""

from backend.core.features.federated.service import (
    FederatedConflictError,
    FederatedError,
    FederatedService,
    options,
    view,
)
from backend.core.features.federated.store import (
    FederatedJobNotFoundError,
    FederatedStore,
    get_federated_store,
    reset_federated_store,
)

__all__ = [
    "FederatedConflictError",
    "FederatedError",
    "FederatedJobNotFoundError",
    "FederatedService",
    "FederatedStore",
    "get_federated_store",
    "options",
    "reset_federated_store",
    "view",
]
