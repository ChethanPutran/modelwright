"""HTTP caching for reference data: answers that only change when the server's code, plugins or role table change.

A catalog (components, stages, automation templates, secret types) is the same on every visit, so the browser is told
how long it may reuse it (``Cache-Control: max-age``) and gets an ``ETag``: after that time it asks again with
``If-None-Match`` and a changed-nothing answer is a bodyless 304. The answers depend on who asks, so ``Vary`` names the
token and the project. Only a 200 answer to a GET of a listed path is touched; data that users edit is never listed.
"""

from __future__ import annotations

import hashlib
from http import HTTPStatus

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Path (after the API prefix) -> seconds a browser may reuse the answer without asking.
REFERENCE_MAX_AGE: dict[str, int] = {
    "/pipelines/stages": 300,
    "/model-studio/components": 300,
    "/plugins/available": 300,
    "/automations/templates": 3600,
    "/secrets/types": 3600,
    "/auth/capabilities": 60,
    "/auth/config": 300,
}
VARY = "Authorization, X-Project-Id"


def etag_of(body: bytes) -> str:
    return f'"{hashlib.sha256(body).hexdigest()[:32]}"'


class ReferenceCacheMiddleware:
    """Adds ``Cache-Control`` and ``ETag`` to reference data and answers a matching ``If-None-Match`` with 304.

    ``revalidate_only`` (a development server, where the code changes under the browser) sets ``no-cache``: the browser
    keeps the answer but asks every time, and the ETag makes that ask cheap."""

    def __init__(self, app: ASGIApp, prefix: str, revalidate_only: bool = False) -> None:
        self.app = app
        self.prefix = prefix.rstrip("/")
        self.revalidate_only = revalidate_only

    def _max_age(self, scope: Scope) -> int | None:
        if scope["type"] != "http" or scope.get("method") != "GET":
            return None
        path: str = scope["path"]
        return REFERENCE_MAX_AGE.get(path[len(self.prefix) :]) if path.startswith(self.prefix) else None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        max_age = self._max_age(scope)
        if max_age is None:
            await self.app(scope, receive, send)
            return
        wanted = Headers(scope=scope).get("if-none-match")
        start: Message | None = None
        chunks: list[bytes] = []

        async def capture(message: Message) -> None:
            nonlocal start
            if message["type"] == "http.response.start":
                start = message
                return
            if message["type"] != "http.response.body" or start is None:
                await send(message)
                return
            chunks.append(message.get("body", b""))
            if message.get("more_body"):
                return
            body = b"".join(chunks)
            if start["status"] != HTTPStatus.OK:
                await send(start)
                await send({"type": "http.response.body", "body": body})
                return
            tag = etag_of(body)
            headers = MutableHeaders(raw=start["headers"])
            headers["ETag"] = tag
            headers["Cache-Control"] = "private, no-cache" if self.revalidate_only else f"private, max-age={max_age}"
            headers["Vary"] = VARY
            if wanted is not None and tag in {t.strip() for t in wanted.split(",")}:
                del headers["content-length"]
                await send(
                    {"type": "http.response.start", "status": HTTPStatus.NOT_MODIFIED, "headers": start["headers"]}
                )
                await send({"type": "http.response.body", "body": b""})
                return
            headers["Content-Length"] = str(len(body))
            await send(start)
            await send({"type": "http.response.body", "body": body})

        await self.app(scope, receive, capture)
