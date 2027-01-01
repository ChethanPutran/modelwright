#!/usr/bin/env python3
"""One required status check for every pull request: ``gate``.

The backend, frontend, code-standards, docker, mcp-server and modelwright-worker workflows run only when matching files change, so none of their jobs
can be a required check (a required check that never starts blocks the merge forever). ``gate`` runs on every pull
request. It reads the ``pull_request.paths`` filter of each of those workflows, decides which of them the changed
files trigger, and waits until every job of those workflows has finished. It fails if any of them failed. A pull
request that triggers none of them (docs only) passes at once.

The path rules are read from the workflow files, so they cannot drift from what actually runs.

    python3 scripts/ci_gate.py --repo OWNER/REPO --sha HEAD_SHA --pr NUMBER     # in the gate workflow
    python3 scripts/ci_gate.py --files a.py b.md                                  # print the expected checks
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

WORKFLOWS_DIR = Path(__file__).resolve().parent.parent / ".github" / "workflows"
GATED_WORKFLOWS = ("backend", "code-standards", "frontend", "docker", "mcp-server", "modelwright-worker")
POLL_SECONDS = 20
TIMEOUT_SECONDS = 45 * 60
FAILED = {"failure", "cancelled", "timed_out", "action_required", "startup_failure", "stale"}
API_ATTEMPTS = 4  # a GitHub API call can fail for a moment; that says nothing about the checks
PASSED = {"success", "neutral", "skipped"}


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """A GitHub Actions path glob as a regex: ``**`` crosses folders, ``*`` and ``?`` stay inside one."""
    out = ""
    i = 0
    while i < len(pattern):
        char = pattern[i]
        if pattern.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif pattern.startswith("**", i):
            out += ".*"
            i += 2
        elif char == "*":
            out += "[^/]*"
            i += 1
        elif char == "?":
            out += "[^/]"
            i += 1
        else:
            out += re.escape(char)
            i += 1
    return re.compile(f"^{out}$")


def matches(patterns: list[str], path: str) -> bool:
    """GitHub's rule: the file counts when a positive pattern matches it and no later negative pattern excludes it."""
    included = False
    for pattern in patterns:
        negated = pattern.startswith("!")
        if glob_to_regex(pattern[1:] if negated else pattern).match(path):
            included = not negated
    return included


def load_workflow(name: str, directory: Path = WORKFLOWS_DIR) -> dict[str, Any]:
    document = yaml.safe_load((directory / f"{name}.yml").read_text())
    if not isinstance(document, dict):
        raise ValueError(f"workflow {name} is not a mapping")
    return document


def pull_request_paths(workflow: dict[str, Any]) -> list[str] | None:
    """The ``pull_request.paths`` filter, or ``None`` when the workflow runs on every pull request."""
    triggers = workflow.get("on", workflow.get(True))  # YAML 1.1 reads the key `on` as the boolean True
    if not isinstance(triggers, dict):
        return None
    pull_request = triggers.get("pull_request")
    if not isinstance(pull_request, dict):
        return None
    paths = pull_request.get("paths")
    return [str(p) for p in paths] if isinstance(paths, list) else None


def job_names(workflow: dict[str, Any]) -> list[str]:
    jobs = workflow.get("jobs") or {}
    return [str((job or {}).get("name") or job_id) for job_id, job in jobs.items()]


def expected_checks(changed_files: list[str], directory: Path = WORKFLOWS_DIR) -> dict[str, list[str]]:
    """Workflow name -> the job names that the changed files make it run."""
    expected: dict[str, list[str]] = {}
    for name in GATED_WORKFLOWS:
        workflow = load_workflow(name, directory)
        paths = pull_request_paths(workflow)
        if paths is None or any(matches(paths, f) for f in changed_files):
            expected[name] = job_names(workflow)
    return expected


def _gh(*args: str) -> Any:
    for attempt in range(1, API_ATTEMPTS + 1):
        result = subprocess.run(["gh", "api", *args], capture_output=True, text=True, check=False)
        if result.returncode == 0:
            return json.loads(result.stdout) if result.stdout.strip() else None
        print(f"gate: GitHub API call failed ({attempt}/{API_ATTEMPTS}): {result.stderr.strip()}", file=sys.stderr)
        if attempt < API_ATTEMPTS:
            time.sleep(POLL_SECONDS)
    raise RuntimeError(f"gate: the GitHub API did not answer after {API_ATTEMPTS} attempts")


def changed_files(repo: str, pr: int) -> list[str]:
    files = _gh("--paginate", f"repos/{repo}/pulls/{pr}/files?per_page=100")
    return [f["filename"] for f in files] + [f["previous_filename"] for f in files if f.get("previous_filename")]


def check_runs(repo: str, sha: str) -> list[dict[str, Any]]:
    pages = _gh("--paginate", "--slurp", f"repos/{repo}/commits/{sha}/check-runs?per_page=100")
    return [run for page in pages for run in page.get("check_runs", [])]


def status_of(name: str, runs: list[dict[str, Any]]) -> str:
    """``pending`` while the job has not started or finished, else ``passed`` or ``failed``. Matrix jobs (``name (x)``) all count."""
    found = [r for r in runs if r["name"] == name or r["name"].startswith(f"{name} (")]
    if not found:
        return "pending"
    if any(r["status"] != "completed" for r in found):
        return "pending"
    if any(r["conclusion"] in FAILED for r in found):
        return "failed"
    return "passed" if all(r["conclusion"] in PASSED for r in found) else "failed"


def wait_for(repo: str, sha: str, needed: list[str]) -> int:
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while True:
        runs = check_runs(repo, sha)
        states = {name: status_of(name, runs) for name in needed}
        print(json.dumps(states), flush=True)
        if any(s == "failed" for s in states.values()):
            failed = ", ".join(n for n, s in states.items() if s == "failed")
            print(f"gate: failed checks: {failed}", file=sys.stderr)
            return 1
        if all(s == "passed" for s in states.values()):
            return 0
        if time.monotonic() > deadline:
            pending = ", ".join(n for n, s in states.items() if s == "pending")
            print(f"gate: timed out waiting for: {pending}", file=sys.stderr)
            return 1
        time.sleep(POLL_SECONDS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", nargs="*", help="print the expected checks for these changed files and exit")
    parser.add_argument("--repo")
    parser.add_argument("--sha")
    parser.add_argument("--pr", type=int)
    args = parser.parse_args()
    if args.files is not None:
        print(json.dumps(expected_checks(args.files), indent=2))
        return 0
    if not (args.repo and args.sha and args.pr):
        parser.error("--repo, --sha and --pr are required (or use --files)")
    expected = expected_checks(changed_files(args.repo, args.pr))
    needed = [job for jobs in expected.values() for job in jobs]
    print(f"gate: workflows triggered: {sorted(expected) or 'none'}; waiting for: {needed or 'nothing'}", flush=True)
    return wait_for(args.repo, args.sha, needed) if needed else 0


if __name__ == "__main__":
    raise SystemExit(main())
