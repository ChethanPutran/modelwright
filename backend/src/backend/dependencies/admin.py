"""Route dependencies of the admin screens (Compute, Bundle): the stores their services use, replaceable in tests."""

from __future__ import annotations

from backend.core.features.bundles.import_store import ImportStore, get_import_store
from backend.core.pipeline.compute.plan import PlanPublisher
from backend.core.pipeline.compute.registration_store import RegistrationStore, get_registration_store
from backend.core.pipeline.compute.samples import SampleStore, get_sample_store


def get_samples() -> SampleStore:
    return get_sample_store()


def get_machine_registrations() -> RegistrationStore:
    return get_registration_store()


def get_node_publisher() -> PlanPublisher:
    """Compute nodes and their plans (D23): the store, and the Redis channel to the nodes' agents."""
    from backend.core.pipeline.compute import node_admin

    return node_admin.publisher()


def get_bundle_imports() -> ImportStore:
    return get_import_store()
