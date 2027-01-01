"""The ``mw-worker`` command: ``init``, ``tunnel``, ``start``, ``status`` and ``stop``."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import os
import socket
import sys
from collections.abc import Sequence

from modelwright_worker import agent, connection, status
from modelwright_worker.home import JOIN_TOKEN_ENV, TUNNEL_ENV, WorkerError, WorkerHome

# What ``init`` sets: the setting, its question, and whether the answer is a secret (typed without echo).
# Asked only on a terminal; a value from the command line or the shell is taken as it is.
QUESTIONS = (
    ("REDIS_URL", "Redis address, redis://:password@host:port/0", True),
    (JOIN_TOKEN_ENV, "Join token from Compute > Register Machine (empty if this machine has joined)", True),
    (TUNNEL_ENV, "ssh options for a tunnel to the server (empty for none)", False),
    ("ARTIFACT_STORE", "Artifact store, the same as the server's: local or s3", False),
)
S3_QUESTIONS = (
    ("S3_ENDPOINT_URL", "S3 address", False),
    ("S3_BUCKET", "S3 bucket", False),
    ("S3_ACCESS_KEY_ID", "S3 access key", True),
    ("S3_SECRET_ACCESS_KEY", "S3 secret key", True),
)


def _say(text: str) -> None:
    sys.stdout.write(f"{text}\n")
    sys.stdout.flush()  # before the output of a command started next


def _ask(name: str, question: str, secret: bool, known: dict[str, str]) -> str:
    """The value from the shell, else the user's answer; an empty answer keeps the one already in ``.env``."""
    if given := os.environ.get(name, "").strip():
        return given
    if not sys.stdin.isatty():
        return ""
    kept = " [keep the current one]" if name in known else ""
    prompt = f"{question}{kept}: "
    return (getpass.getpass(prompt) if secret else input(prompt)).strip()


def init(home: WorkerHome, tunnel: str | None) -> int:
    known = home.settings() if home.env_file.is_file() else {}
    answers = {TUNNEL_ENV: tunnel} if tunnel else {}
    for name, question, secret in QUESTIONS:
        if name not in answers and (value := _ask(name, question, secret, known)):
            answers[name] = value
    if {**known, **answers}.get("ARTIFACT_STORE") == "s3":
        for name, question, secret in S3_QUESTIONS:
            if value := _ask(name, question, secret, known):
                answers[name] = value
    values = {**known, **answers}
    if "REDIS_URL" not in values:
        raise WorkerError("REDIS_URL is needed: run this in a terminal, or set it in the environment first.")
    connection.redis_address(values["REDIS_URL"])
    home.create(answers)
    _say(f"Settings are in {home.env_file} (readable by you only).")
    _say(f"Next: {'mw-worker tunnel, then ' if values.get(TUNNEL_ENV) else ''}mw-worker start")
    return 0


def tunnel(home: WorkerHome) -> int:
    environment = home.environment()
    connection.open_tunnel(environment)
    connection.check_redis(environment)
    _say("The tunnel is open and Redis accepts the login.")
    return 0


def start(home: WorkerHome, layout: str | None) -> int:
    environment = home.environment()
    connection.check_redis(environment)
    return agent.start(environment, layout)


def show_status(home: WorkerHome, all_machines: bool) -> int:
    environment = home.environment()
    agents = agent.running_agents(agent.log_folder(environment))
    _say("Node agent: " + (", ".join(f"running (pid {a.pid})" for a in agents) or "not running"))
    workers, tasks = asyncio.run(status.read(connection.check_redis(environment)))
    _say("\n" + status.report(workers, tasks, None if all_machines else socket.gethostname()))
    return 0


def stop(home: WorkerHome, workers: bool) -> int:
    environment = home.environment()
    agents = agent.running_agents(agent.log_folder(environment))
    for running in agents:
        agent.stop(running)
        _say(f"Stopped the node agent (pid {running.pid}).")
    if not agents:
        _say("No node agent is running.")
    if workers:
        agent.drain_workers(environment)
    else:
        _say("Workers it started keep running. To stop them after their current step: mw-worker stop --workers")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mw-worker", description="Run this machine as a Modelwright worker.")
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser(
        "init",
        help="write this machine's settings (asks for them)",
        description="Writes the settings into MW_HOME or ~/.modelwright. Secrets are asked for, or read from the "
        "environment (REDIS_URL, MW_JOIN_TOKEN, S3_...), never taken as arguments: other users can see those.",
    )
    setup.add_argument("--tunnel", help='ssh options, e.g. "-L 127.0.0.1:16379:<redis host>:6379 user@server"')
    commands.add_parser("tunnel", help="open the SSH tunnel to the server in the background")
    begin = commands.add_parser("start", help="check Redis, then start the node agent in the background")
    begin.add_argument(
        "--layout",
        choices=["single", "auto"],
        help="until the machine has a plan on the Compute page: one worker with every GPU (single, the default) or "
        "one per GPU and a CPU worker (auto)",
    )
    show = commands.add_parser("status", help="show the agent, this machine's workers and their jobs")
    show.add_argument("--all", action="store_true", help="every machine, and the jobs still waiting")
    end = commands.add_parser("stop", help="stop the node agent")
    end.add_argument("--workers", action="store_true", help="also stop its workers, after their current step")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    home = WorkerHome.from_environment(os.environ)
    try:
        match args.command:
            case "init":
                return init(home, args.tunnel)
            case "tunnel":
                return tunnel(home)
            case "start":
                return start(home, args.layout)
            case "status":
                return show_status(home, args.all)
            case _:
                return stop(home, args.workers)
    except WorkerError as err:
        sys.stderr.write(f"mw-worker: {err}\n")
        return 1
    except (KeyboardInterrupt, EOFError):
        sys.stderr.write("\nmw-worker: cancelled\n")
        return 130


if __name__ == "__main__":
    sys.exit(main())
