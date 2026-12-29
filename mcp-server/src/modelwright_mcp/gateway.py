"""Calls to Modelwright: each runs the synchronous SDK in a thread, has a deadline, and fails with one plain sentence."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from typing import Any

import httpx
from mcp.server.mcpserver.exceptions import ToolError
from modelwright import Client, ModelwrightError

from modelwright_mcp.config import Config

logger = logging.getLogger(__name__)

# The MCP client gives up after 30 s, so a tool has to answer, with a result or an error, well before that.
CALL_SECONDS = 20.0
MAX_DETAIL_CHARS = 300
BAD_REQUEST, UNAUTHORIZED, FORBIDDEN, NOT_FOUND, CONFLICT, UNPROCESSABLE = 400, 401, 403, 404, 409, 422

# An absolute path of the server's disk, but not the path inside a URL (which follows "/", ":" or a word character).
_PATH = re.compile(r"(?<![\w:/.])/(?:[^\s/'\"]+/)+([^\s/'\",;:)]*)")


def plain(detail: str) -> str:
    """A server message as one short line: no stack trace after it, and paths cut to their last part."""
    line = next((part.strip() for part in detail.splitlines() if part.strip()), "no reason given")
    return _PATH.sub(r"…/\1", line)[:MAX_DETAIL_CHARS].rstrip(". ")


def explain(error: ModelwrightError, role: str) -> str:
    """What to do about an answer other than success; ``role`` is what the refused call needs."""
    if error.status_code == UNAUTHORIZED:
        return "Modelwright refused its API token; set a valid MW_TOKEN for the MCP server and restart it."
    if error.status_code == FORBIDDEN:
        return f"Modelwright does not allow this for the MCP server's token ({plain(error.detail)}); it needs {role}."
    if error.status_code == NOT_FOUND:
        return f"Modelwright did not find it ({plain(error.detail)}); check the id or name with the matching list tool."
    if error.status_code in (BAD_REQUEST, CONFLICT, UNPROCESSABLE):
        return f"Modelwright refused the request: {plain(error.detail)}."
    return f"Modelwright failed with error {error.status_code}; look at its server log and try again."


class Gateway:
    """Runs SDK calls for the tools. The caller's MCP token never gets here: the SDK holds Modelwright's own."""

    def __init__(self, config: Config, http: httpx.Client | None = None, call_seconds: float = CALL_SECONDS) -> None:
        self.call_seconds = call_seconds
        self._url = config.url
        self.client = Client(
            base_url=config.url,
            token=config.token,
            project_id=config.project,
            http=http or httpx.Client(timeout=call_seconds),
        )

    async def call(
        self,
        function: Callable[..., Any],
        *args: Any,
        role: str = "the viewer role in this project",
        seconds: float | None = None,
        on_timeout: str = "Modelwright did not answer in time; it may be busy, so try again in a moment.",
    ) -> Any:
        """``function(*args)`` in a thread. A call that overruns is left to end on its own (HTTP timeout)."""
        try:
            return await asyncio.wait_for(asyncio.to_thread(function, *args), seconds or self.call_seconds)
        except ModelwrightError as exc:
            raise ToolError(explain(exc, role)) from exc
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise ToolError(on_timeout) from exc
        except httpx.HTTPError as exc:
            logger.warning("Modelwright at %s cannot be reached: %s", self._url, type(exc).__name__)
            raise ToolError("Modelwright is not running or cannot be reached; start it or correct MW_URL.") from exc
        except (ValueError, KeyError, TypeError) as exc:  # not the API's JSON: another program on that port
            logger.warning("Unexpected answer from %s: %s", self._url, type(exc).__name__)
            raise ToolError("The program at MW_URL did not answer like Modelwright; check MW_URL.") from exc
