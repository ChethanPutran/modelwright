"""The ``mw`` command: run a saved pipeline, follow runs and read their logs, list models, datasets and deployments."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from typing import Any

import httpx

from modelwright.client import FINISHED, Client, ModelwrightError


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, default=str))


def _table(rows: list[dict[str, Any]], columns: Sequence[str]) -> None:
    if not rows:
        print("(none)")
        return
    cells = [[str(row.get(c, "") if row.get(c) is not None else "") for c in columns] for row in rows]
    widths = [max(len(c), *(len(r[i]) for r in cells)) for i, c in enumerate(columns)]
    print("  ".join(c.upper().ljust(w) for c, w in zip(columns, widths, strict=True)))
    for row in cells:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths, strict=True)))


def _run(client: Client, args: argparse.Namespace) -> int:
    started = client.pipelines.run(args.pipeline)
    execution_id = str(started.get("execution_id"))
    print(f"Started run {execution_id}")
    if args.no_wait:
        return 0
    final = client.runs.wait(execution_id)
    print(f"Run {execution_id} {final.get('status')}")
    return 0 if final.get("status") == "completed" else 1


def _status(client: Client, args: argparse.Namespace) -> int:
    if args.run_id:
        status = client.runs.get(args.run_id)
        _print_json(status)
        return 0 if str(status.get("status")) not in FINISHED - {"completed"} else 1
    _table(client.runs.list(args.limit), ("execution_id", "pipeline_name", "status", "started_at"))
    return 0


def _logs(client: Client, args: argparse.Namespace) -> int:
    result = client.runs.logs(args.run_id, tail=args.tail, node_id=args.node)
    for line in result.get("logs") or []:
        print(line if isinstance(line, str) else json.dumps(line, default=str))
    return 0


def _listing(
    area: Callable[[Client], list[dict[str, Any]]], columns: Sequence[str]
) -> Callable[[Client, argparse.Namespace], int]:
    def command(client: Client, args: argparse.Namespace) -> int:
        if args.json:
            _print_json(area(client))
        else:
            _table(area(client), columns)
        return 0

    return command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mw", description="Modelwright command line (MW_URL, MW_TOKEN, MW_PROJECT).")
    parser.add_argument("--url", help="API base URL (default $MW_URL or http://localhost:8000/api/v1)")
    parser.add_argument("--project", help="project id (default $MW_PROJECT)")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="start a saved pipeline (by name or id) and follow it")
    run.add_argument("pipeline")
    run.add_argument("--no-wait", action="store_true", help="print the run id and return")
    run.set_defaults(func=_run)

    status = sub.add_parser("status", help="recent runs, or one run")
    status.add_argument("run_id", nargs="?")
    status.add_argument("--limit", type=int, default=20)
    status.set_defaults(func=_status)

    logs = sub.add_parser("logs", help="a run's log lines")
    logs.add_argument("run_id")
    logs.add_argument("--tail", type=int, default=100)
    logs.add_argument("--node", help="only this step")
    logs.set_defaults(func=_logs)

    for name, helptext, area, columns in (
        (
            "models",
            "registered models",
            lambda c: c.models.list(),
            ("name", "latest_version", "production_version", "task"),
        ),
        ("datasets", "datasets", lambda c: c.datasets.list(), ("id", "name", "kind", "size_bytes")),
        (
            "deployments",
            "deployments",
            lambda c: c.deployments.list(),
            ("deployment_id", "model_name", "model_version", "status"),
        ),
    ):
        listing = sub.add_parser(name, help=helptext)
        listing.add_argument("--json", action="store_true")
        listing.set_defaults(func=_listing(area, columns))
    return parser


def main(argv: Sequence[str] | None = None, client: Client | None = None) -> int:
    """Entry point; ``client`` lets tests pass one over an in-process app."""
    args = build_parser().parse_args(argv)
    client = client or Client(base_url=args.url, project_id=args.project)
    try:
        code: int = args.func(client, args)
    except ModelwrightError as exc:
        print(f"mw: {exc}", file=sys.stderr)
        return 2
    except httpx.TransportError as exc:
        print(f"mw: cannot reach {client.base_url}: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    sys.exit(main())
