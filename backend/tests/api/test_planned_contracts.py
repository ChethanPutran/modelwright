"""The planned API contracts (docs/design/d21): examples are valid, routes answer 501, and none is hidden by a real route."""

import importlib
import pkgutil
import re

import pytest
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

from backend.api import schemas
from backend.api.planned import admin, data_train, home_build, ship, studio
from backend.api.planned.base import PLANNED, PlannedEndpoint
from backend.api.schemas import common, data_pipelines, evaluation
from backend.api.schemas.base import Contract
from backend.main import app

# Contracts of planned routes, and of implemented routes (moved to api/schemas).
SCHEMA_MODULES = [
    importlib.import_module(f"{schemas.__name__}.{m.name}") for m in pkgutil.iter_modules(schemas.__path__)
]
MODULES = [admin, data_train, home_build, ship, studio, *SCHEMA_MODULES]
MODELS = [
    obj
    for module in MODULES
    for obj in vars(module).values()
    if isinstance(obj, type) and issubclass(obj, Contract) and obj.__module__ == module.__name__
]


def _concrete(path: str) -> str:
    return re.sub(r"{\w+}", "x1", path)


@pytest.mark.parametrize("model", [m for m in MODELS if m.EXAMPLE], ids=lambda m: m.__name__)
def test_example_validates(model: type[Contract]) -> None:
    model.model_validate(model.EXAMPLE)


def test_every_model_with_an_example_is_documented_with_it() -> None:
    schemas = app.openapi()["components"]["schemas"]
    for model in MODELS:
        if model.EXAMPLE and model.__name__ in schemas:
            assert schemas[model.__name__].get("examples"), model.__name__


def test_every_planned_route_is_reached_and_answers_501() -> None:
    """A real route that matches the same request first would hide the planned one: then this gets its answer.

    Nothing may be planned: every contract has been implemented, so the loop can be empty."""
    client = TestClient(app)
    for endpoint in PLANNED:
        body = None
        if endpoint.request is not None:
            body = endpoint.request.EXAMPLE if issubclass(endpoint.request, Contract) else {}
        response = client.request(endpoint.method, "/api/v1" + _concrete(endpoint.path), json=body)
        if response.status_code == 422 and not (endpoint.request and endpoint.request.EXAMPLE):
            continue  # no example body to send; the route was reached (a real route would not know this body)
        assert response.status_code == 501, (endpoint.method, endpoint.path, response.text)
        assert endpoint.screen in response.json()["detail"]


@pytest.mark.parametrize(
    "endpoint",
    [e for e in PLANNED if e.example is not None],
    ids=lambda e: f"{e.method} {e.path}",
)
def test_route_example_validates_against_its_response(endpoint: PlannedEndpoint) -> None:
    TypeAdapter(endpoint.response).validate_python(endpoint.example)


def _without_none(value: object) -> object:
    """The example as OpenAPI publishes it (FastAPI leaves out None values)."""
    if isinstance(value, dict):
        return {k: _without_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_without_none(v) for v in value]
    return value


def test_route_example_is_published_in_openapi() -> None:
    spec = app.openapi()
    for endpoint in PLANNED:
        if endpoint.example is None:
            continue
        operation = spec["paths"][f"/api/v1{endpoint.path}"][endpoint.method.lower()]
        assert any(
            r.get("content", {}).get("application/json", {}).get("example") == _without_none(endpoint.example)
            for r in operation["responses"].values()
        )


@pytest.mark.parametrize(
    "endpoint",
    [e for e in PLANNED if e.examples],
    ids=lambda e: f"{e.method} {e.path}",
)
def test_keyed_examples_validate_and_are_published_by_parameter(endpoint: PlannedEndpoint) -> None:
    """Examples keyed by a path value (one dataset's statistics on its own screen) are valid and in OpenAPI."""
    assert endpoint.examples
    for value in endpoint.examples.values():
        TypeAdapter(endpoint.response).validate_python(value)
    operation = app.openapi()["paths"][f"/api/v1{endpoint.path}"][endpoint.method.lower()]
    assert operation["x-examples-param"] == re.findall(r"{(\w+)}", endpoint.path)[-1]
    published = next(
        r["content"]["application/json"]["examples"]
        for r in operation["responses"].values()
        if "examples" in r.get("content", {}).get("application/json", {})
    )
    assert {k: v["value"] for k, v in published.items()} == {k: _without_none(v) for k, v in endpoint.examples.items()}


def test_keyed_examples_need_a_path_parameter() -> None:
    from fastapi import APIRouter

    from backend.api.planned.base import planned

    with pytest.raises(ValueError, match="need one in the path"):
        planned(APIRouter(), "GET", "/things", screen="X", summary="x", examples={"a": {}})


def test_fundus_tile_draws_the_designs_gradient_as_an_svg_data_url() -> None:
    from urllib.parse import unquote

    url = common.fundus_tile(92, 70, 0.5, [("#F2D3A8", 0, 12), ("#B5735A", 13, 62)], rotate_degrees=3)
    assert url.startswith("data:image/svg+xml;utf8,")
    svg = unquote(url.split(",", 1)[1])
    # A CSS "circle" gradient reaches the farthest corner: hypot(46, 35) from the centre.
    assert 'cx="46.0" cy="35.0" r="57.8"' in svg
    assert 'transform="rotate(3 46 35)"' in svg
    assert "rotate" not in unquote(common.fundus_tile(92, 70, 0.5, [("#000000", 0, 100)]))


def test_example_thumbnails_are_inline_so_the_contract_preview_shows_them() -> None:
    samples = data_pipelines.DataPreview.EXAMPLE["samples"]
    assert all(s["thumbnail_url"].startswith("data:image/svg+xml") for s in samples)
    mistakes = evaluation.EvaluationReport.EXAMPLE["mistakes_preview"]
    assert all(m["image_url"].startswith("data:image/svg+xml") for m in mistakes)
