"""Settings of the MCP server, read from the environment only (never from the command line, which other users can see)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

DEFAULT_URL = "http://127.0.0.1:8100/api/v1"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 9101
MAX_PORT = 65535
MIN_TOKEN_CHARS = 32


class ConfigError(ValueError):
    """The environment does not allow the server to start; the message says what to set."""


@dataclass(frozen=True)
class Config:
    """Where Modelwright is, where to listen and who may call. Tokens are left out of ``repr``."""

    mcp_token: str = field(repr=False)
    url: str = DEFAULT_URL
    token: str | None = field(default=None, repr=False)
    project: str | None = None
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    extra_hosts: tuple[str, ...] = ()

    @property
    def allowed_hosts(self) -> list[str]:
        """``Host`` header values the server answers to: this machine's own names and ``MW_MCP_ALLOWED_HOSTS``.

        An entry without a port is accepted with any port.
        """
        hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
        for name in self.extra_hosts:
            has_port = name.rpartition(":")[2].isdigit() and not name.endswith("]")
            hosts += [name] if has_port or name.endswith(":*") else [name, f"{name}:*"]
        return hosts


def load(env: Mapping[str, str] = os.environ) -> Config:
    """The settings in ``env``; raises ``ConfigError`` when the server must not start with them."""

    def read(name: str) -> str:
        return env.get(name, "").strip()

    mcp_token = read("MW_MCP_TOKEN")
    if len(mcp_token) < MIN_TOKEN_CHARS:
        raise ConfigError(
            f"Set MW_MCP_TOKEN to a random token of at least {MIN_TOKEN_CHARS} characters, "
            "for example the output of: openssl rand -hex 32"
        )
    token = read("MW_TOKEN") or None
    if token == mcp_token:
        raise ConfigError("MW_MCP_TOKEN and MW_TOKEN must be two different tokens")
    port = read("MW_MCP_PORT") or str(DEFAULT_PORT)
    if not port.isdecimal() or not 1 <= int(port) <= MAX_PORT:
        raise ConfigError(f"MW_MCP_PORT must be a port number from 1 to {MAX_PORT}")
    return Config(
        mcp_token=mcp_token,
        url=read("MW_URL") or DEFAULT_URL,
        token=token,
        project=read("MW_PROJECT") or None,
        host=read("MW_MCP_HOST") or DEFAULT_HOST,
        port=int(port),
        extra_hosts=tuple(part.strip() for part in env.get("MW_MCP_ALLOWED_HOSTS", "").split(",") if part.strip()),
    )
