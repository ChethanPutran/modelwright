"""No implemented route answers with a contract EXAMPLE (docs/design/d21): examples are API documentation only.

Every parameterless GET route of the app is called on an empty runtime folder; a response that is, or contains, one of
the contracts' examples fails. Screens get their data from the database, which the demo seed fills (ISS-0190).
"""

import importlib
import json
import pkgutil
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.api import schemas
from backend.api.schemas.base import Contract
from backend.main import app

MODULES = [importlib.import_module(f"{schemas.__name__}.{m.name}") for m in pkgutil.iter_modules(schemas.__path__)]
EXAMPLES: list[Any] = [
    obj.EXAMPLE
    for module in MODULES
    for obj in vars(module).values()
    if isinstance(obj, type) and issubclass(obj, Contract) and obj.__module__ == module.__name__ and obj.EXAMPLE
]
# An example this small (a bare id, an empty object) can match real data by chance.
MIN_EXAMPLE_SIZE = 60

ROUTES = sorted(
    path
    for path, ops in app.openapi()["paths"].items()
    if "get" in ops and "{" not in path and path.startswith("/api/v1")
)


# Catalogs the code itself defines (providers, tasks, steps, defaults). Their entries match the examples, which were
# modelled on them; they are not made-up data. Add a route here only for a list the platform really defines.
CODE_DEFINED_CATALOGS = {
    "/api/v1/compute/backends",
    "/api/v1/compute/runtimes",
    "/api/v1/data-generators/kinds",
    "/api/v1/data-sources/providers",
    "/api/v1/model-studio/capabilities",
    "/api/v1/model-studio/import-sources",
    "/api/v1/model-studio/tasks",
    "/api/v1/notification-settings",
    "/api/v1/onboarding",
    "/api/v1/training/configs",
    "/api/v1/workspace/empty-states",
}


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


EXAMPLE_TEXT = {_canonical(e) for e in EXAMPLES if len(_canonical(e)) >= MIN_EXAMPLE_SIZE}


def _contains_example(value: Any) -> str | None:
    if isinstance(value, dict | list) and _canonical(value) in EXAMPLE_TEXT:
        return _canonical(value)[:120]
    children = value.values() if isinstance(value, dict) else value if isinstance(value, list) else []
    for child in children:
        found = _contains_example(child)
        if found:
            return found
    return None


def test_there_are_examples_and_routes_to_check() -> None:
    assert EXAMPLE_TEXT
    assert ROUTES


@pytest.mark.parametrize("path", ROUTES)
def test_route_does_not_return_a_contract_example(path: str) -> None:
    if path in CODE_DEFINED_CATALOGS:
        pytest.skip("a catalog the code defines")
    client = TestClient(app)
    response = client.get(path)
    if response.status_code != 200 or "json" not in response.headers.get("content-type", ""):
        return  # an error, a stream or a file: no JSON body to compare
    found = _contains_example(response.json())
    assert found is None, f"GET {path} returned a contract example: {found}"
