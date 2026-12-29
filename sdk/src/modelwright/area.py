"""The base of the client's areas (``client.runs``, ``client.graphs``, ...): each sends its calls through the client."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from modelwright.client import Client


class Area:
    def __init__(self, client: Client) -> None:
        self._client = client

    def _get(self, path: str, **params: Any) -> Any:
        """GET with the query parameters that are not None."""
        return self._client.request("GET", path, params={k: v for k, v in params.items() if v is not None})
