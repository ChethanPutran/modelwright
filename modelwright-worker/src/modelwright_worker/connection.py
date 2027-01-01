"""Reaching the server's Redis: the optional SSH tunnel, and a check that says which part of the way fails."""

from __future__ import annotations

import shlex
import socket
import subprocess
from collections.abc import Mapping
from urllib.parse import urlsplit

from redis import Redis
from redis.exceptions import AuthenticationError, RedisError

from modelwright_worker.home import TUNNEL_ENV, WorkerError

CONNECT_TIMEOUT_SECONDS = 5
DEFAULT_REDIS_PORT = 6379
# Never repeats the address, which holds the password.
_BAD_ADDRESS = (
    "REDIS_URL is not a valid address; it looks like redis://:password@host:6379/0. "
    "Write special characters of the password in percent form, e.g. # as %23 and / as %2F."
)


def tunnel_command(tunnel: str) -> list[str]:
    """The ``ssh`` command for ``MW_TUNNEL``: its ``-L`` options and the server, as typed after ``ssh``."""
    return ["ssh", "-f", "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30", *shlex.split(tunnel)]


def open_tunnel(environment: Mapping[str, str]) -> None:
    """Start the tunnel in the background; ``ssh`` may ask for a password in the terminal."""
    tunnel = environment.get(TUNNEL_ENV, "").strip()
    if not tunnel:
        raise WorkerError(
            f"No tunnel is set. Put the ssh options into {TUNNEL_ENV}, for example "
            f'mw-worker init --tunnel "-L 127.0.0.1:16379:<redis host>:6379 user@server".'
        )
    try:
        code = subprocess.run(tunnel_command(tunnel), check=False).returncode
    except FileNotFoundError as err:
        raise WorkerError("ssh is not installed on this machine.") from err
    if code != 0:
        raise WorkerError(f"ssh could not open the tunnel (exit code {code}); its message is above.")


def redis_address(url: str) -> tuple[str, int]:
    """Host and port of a Redis URL."""
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port or DEFAULT_REDIS_PORT
    except ValueError as err:
        raise WorkerError(_BAD_ADDRESS) from err
    if parts.scheme not in {"redis", "rediss"} or not host:
        raise WorkerError(_BAD_ADDRESS)
    return host, port


def check_redis(environment: Mapping[str, str]) -> str:
    """Connect to Redis and log in; returns its URL. The open port alone only proves that a tunnel is up, and a
    worker in the background would show a refused password in its log only."""
    url = environment.get("REDIS_URL", "").strip()
    if not url:
        raise WorkerError("REDIS_URL is not set. Run 'mw-worker init' to set it.")
    host, port = redis_address(url)
    try:
        socket.create_connection((host, port), timeout=CONNECT_TIMEOUT_SECONDS).close()
    except OSError as err:
        hint = "Run 'mw-worker tunnel' first." if environment.get(TUNNEL_ENV) else "Is the server reachable from here?"
        raise WorkerError(f"Nothing answers at {host}:{port} (Redis): {err}. {hint}") from err
    client = Redis.from_url(url, socket_timeout=CONNECT_TIMEOUT_SECONDS)
    try:
        client.ping()
    except AuthenticationError as err:
        raise WorkerError("Redis refused the login. Check the password in REDIS_URL against the server's.") from err
    except RedisError as err:
        raise WorkerError(f"Redis at {host}:{port} did not accept the connection: {err}") from err
    finally:
        client.close()
    return url
