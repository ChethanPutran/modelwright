"""Reference data is cached by the browser; data users edit is not (api/http_cache.py)."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from backend.api.http_cache import REFERENCE_MAX_AGE, ReferenceCacheMiddleware

PREFIX = "/api/v1"


def _client(revalidate_only: bool = False) -> TestClient:
    app = FastAPI()
    app.add_middleware(ReferenceCacheMiddleware, prefix=PREFIX, revalidate_only=revalidate_only)

    @app.get(f"{PREFIX}/secrets/types")
    def types() -> dict[str, list[str]]:
        return {"kinds": ["a", "b"]}

    @app.get(f"{PREFIX}/runs")
    def runs() -> dict[str, list[str]]:
        return {"runs": []}

    @app.post(f"{PREFIX}/secrets/types")
    def post_types() -> dict[str, bool]:
        return {"ok": True}

    @app.get(f"{PREFIX}/automations/templates")
    def missing() -> JSONResponse:
        return JSONResponse({"detail": "nope"}, status_code=404)

    return TestClient(app)


def test_reference_data_is_cacheable_and_tagged() -> None:
    response = _client().get(f"{PREFIX}/secrets/types")
    assert response.status_code == 200
    assert response.json() == {"kinds": ["a", "b"]}
    assert response.headers["cache-control"] == f"private, max-age={REFERENCE_MAX_AGE['/secrets/types']}"
    assert response.headers["etag"].startswith('"')
    assert "Authorization" in response.headers["vary"] and "X-Project-Id" in response.headers["vary"]
    assert int(response.headers["content-length"]) == len(response.content)


def test_asking_again_with_the_tag_is_a_bodyless_304_and_a_changed_tag_gets_the_data() -> None:
    client = _client()
    tag = client.get(f"{PREFIX}/secrets/types").headers["etag"]
    same = client.get(f"{PREFIX}/secrets/types", headers={"If-None-Match": tag})
    assert same.status_code == 304
    assert same.content == b""
    assert same.headers["etag"] == tag
    other = client.get(f"{PREFIX}/secrets/types", headers={"If-None-Match": '"stale"'})
    assert other.status_code == 200
    assert other.json() == {"kinds": ["a", "b"]}


def test_data_that_changes_is_never_cached() -> None:
    client = _client()
    response = client.get(f"{PREFIX}/runs")
    assert "cache-control" not in response.headers
    assert "etag" not in response.headers
    assert "cache-control" not in client.post(f"{PREFIX}/secrets/types").headers


def test_an_error_answer_is_left_alone() -> None:
    response = _client().get(f"{PREFIX}/automations/templates")
    assert response.status_code == 404
    assert "cache-control" not in response.headers


def test_a_development_server_keeps_the_answer_but_asks_every_time() -> None:
    response = _client(revalidate_only=True).get(f"{PREFIX}/secrets/types")
    assert response.headers["cache-control"] == "private, no-cache"
    assert "etag" in response.headers
