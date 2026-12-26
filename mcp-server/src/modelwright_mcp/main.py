"""The ``modelwright-mcp`` command: reads the environment, checks it and serves until stopped. It takes no arguments."""

from __future__ import annotations

import ipaddress
import logging
import sys

import httpx
import uvicorn

from modelwright_mcp.app import build_app
from modelwright_mcp.config import Config, ConfigError, load

logger = logging.getLogger(__name__)


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def serve(config: Config) -> None:
    """Serve ``config`` until the process is stopped."""
    modelwright = httpx.URL(config.url).netloc.decode()  # no user:password part
    logger.info("Serving MCP at http://%s:%d/mcp for Modelwright at %s", config.host, config.port, modelwright)
    if not _is_loopback(config.host):
        logger.warning("Listening on %s: other machines may reach this port, and it is plain HTTP", config.host)
    uvicorn.run(build_app(config), host=config.host, port=config.port, log_config=None)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if len(sys.argv) > 1:
        logger.error("modelwright-mcp takes no arguments; its settings are environment variables (see the README)")
        return 2
    try:
        config = load()
    except ConfigError as exc:
        logger.error("Not started: %s", exc)
        return 2
    serve(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
